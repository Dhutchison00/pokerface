#![allow(dead_code)]
//! `solver_v2`: Pluribus-style multi-way blueprint trainer & real-time depth-limited k-continuation
//! search engine (Scope #2: 8-seat table capped at 3-way postflop with lean/medium/rich menus).

mod abstraction;
mod arena;
mod blueprint;
mod cards;
mod config;
mod cuda_gpu;
mod eval;
mod exact_hu;
mod flop_dl;
mod json;
mod mccfr;
mod mmap;
mod rng;
mod search;
mod tree;
mod turn_net;

use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use abstraction::CardAbstraction;
use arena::{run_match, AgentKind};
use blueprint::{InferenceBlueprint, TrainingBlueprint};
use config::{LimpMode, OverflowMode, SolverConfig};
use json::Json;
use mccfr::{train, OpponentProfile, TrainParams};
use search::{run_search_cached_with_net, run_search_with_net, SearchCache, SearchRequest};
use tree::GameTree;

fn usage() {
    eprintln!(
        "solver_v2 — Pluribus-style multi-way blueprint + depth-limited k-continuation solver\n\
         \n\
         Subcommands:\n\
           estimate       Dry-run betting tree size and exact RAM requirements\n\
           build-buckets  Build potential-aware k-means card abstraction (.bkt)\n\
           train          Train blueprint via parallel Linear External-Sampling MCCFR\n\
           export-preflop Export preflop charts (lines.py keys) to JSON\n\
           search         Run one real-time depth-limited k-continuation subgame solve (JSON)\n\
           serve          Persistent JSON-lines daemon (keeps blueprint loaded in RAM)\n\
           match          Duplicate-deal multi-way bb/100 evaluation arena\n\
           gen-turn-data       Generate exact HU Turn PBS dataset (.tdt) for TurnValueNet\n\
           gen-rebel-turn-data Generate ReBeL Flop-equilibrium Turn PBS dataset (.tdt)\n\
           train-turn-net      Train neural TurnValueNet (.tvn) from .tdt dataset(s)\n\
           eval-check     Evaluate 7-card hands from stdin (cross-check against Python)\n"
    );
}

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn build_config_from_args(args: &[String]) -> Result<SolverConfig, String> {
    let mut cfg = if let Some(path) = get_arg(args, "--config") {
        SolverConfig::load_file(path)?
    } else {
        let preset = get_arg(args, "--preset").unwrap_or_else(|| "lean".into());
        let default_players = match preset.to_ascii_lowercase().as_str() {
            "hu200_multi" | "hu200_server_max" | "hu_mtt_server" => 2,
            "3max" | "3max_mtt_server" => 3,
            "4max_mtt_server" => 4,
            "6max_cash"
            | "6max_cash_local_max"
            | "6max_cash_server_max"
            | "6max_cash_5w_server"
            | "6max_cash_clean_5w"
            | "6max_cash_limp_5w" => 6,
            _ => 8,
        };
        let players: usize = get_arg(args, "--players")
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_players);
        let default_stack = match preset.to_ascii_lowercase().as_str() {
            "hu200_multi" | "hu200_server_max" | "8max_cash_deep_5w" => 200.0,
            "6max_cash"
            | "8max_cash"
            | "6max_cash_local_max"
            | "6max_cash_server_max"
            | "8max_cash_server_max"
            | "6max_cash_5w_server"
            | "6max_cash_clean_5w"
            | "6max_cash_limp_5w"
            | "8max_cash_5w_server"
            | "8max_cash_limp_5w"
            | "8max_mtt_5w_server"
            | "desktop_deep" => 100.0,
            "8max_mtt_limp_5w" | "4max_mtt_server" | "3max_mtt_server" => 50.0,
            _ => 40.0,
        };
        let stack: f64 = get_arg(args, "--stack")
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_stack);
        SolverConfig::preset(&preset, players, stack)?
    };

    if let Some(v) = get_arg(args, "--players").and_then(|s| s.parse().ok()) { cfg.num_players = v; }
    if let Some(v) = get_arg(args, "--stack").and_then(|s| s.parse().ok()) { cfg.stack_bb = v; }
    if let Some(v) = get_arg(args, "--ante").and_then(|s| s.parse().ok()) { cfg.ante_bb = v; }
    if let Some(v) = get_arg(args, "--rake-pct").and_then(|s| s.parse().ok()) { cfg.rake_pct = v; }
    if let Some(v) = get_arg(args, "--rake-cap").and_then(|s| s.parse().ok()) { cfg.rake_cap_bb = v; }
    if let Some(v) = get_arg(args, "--limp") { cfg.limp_mode = LimpMode::parse(&v)?; }
    if let Some(v) = get_arg(args, "--max-overlimps").and_then(|s| s.parse().ok()) { cfg.max_overlimps = v; }
    if let Some(v) = get_arg(args, "--max-limp-iso-raises").and_then(|s| s.parse().ok()) { cfg.max_limp_iso_raises = v; }
    if has_flag(args, "--mw45-lean") { cfg.mw45_postflop = Some(SolverConfig::lean_mw45_postflop()); }
    if let Some(v) = get_arg(args, "--overflow") { cfg.overflow_mode = OverflowMode::parse(&v)?; }
    if let Some(v) = get_arg(args, "--max-postflop").and_then(|s| s.parse().ok()) { cfg.max_postflop_players = v; }
    if let Some(v) = get_arg(args, "--max-3bet-postflop").and_then(|s| s.parse().ok()) { cfg.max_postflop_3bet_players = v; }
    if let Some(v) = get_arg(args, "--buckets").and_then(|s| s.parse().ok()) {
        cfg.flop_buckets = v;
        cfg.turn_buckets = v;
        cfg.river_buckets = v;
    }
    Ok(cfg)
}

fn cmd_estimate(args: &[String]) -> Result<(), String> {
    let cfg = build_config_from_args(args)?;
    let t0 = Instant::now();
    let tree = GameTree::build(cfg.clone());
    let dt = t0.elapsed().as_secs_f64();
    let st = &tree.stats;

    let mut out = BTreeMap::new();
    out.insert("config".into(), cfg.to_json());
    out.insert("build_secs".into(), Json::Num((dt * 1000.0).round() / 1000.0));
    out.insert("total_nodes".into(), Json::Num(st.total_nodes as f64));
    out.insert(
        "decision_nodes".into(),
        Json::Arr(st.decision_nodes.iter().map(|&x| Json::Num(x as f64)).collect()),
    );
    out.insert("terminal_folds".into(), Json::Num(st.terminal_folds as f64));
    out.insert("terminal_showdowns".into(), Json::Num(st.terminal_showdowns as f64));
    out.insert("overflow_showdowns".into(), Json::Num(st.overflow_showdowns as f64));
    out.insert("flop_entries_hu".into(), Json::Num(st.flop_entries_hu as f64));
    out.insert("flop_entries_3way".into(), Json::Num(st.flop_entries_3way as f64));
    out.insert("flop_entries_4plus".into(), Json::Num(st.flop_entries_4plus as f64));
    out.insert("turn_entries".into(), Json::Num(tree.turn_entries.len() as f64));
    out.insert("river_entries".into(), Json::Num(tree.river_entries.len() as f64));
    out.insert("regret_entries".into(), Json::Num(st.total_regret_entries as f64));
    out.insert(
        "training_ram_gb".into(),
        Json::Num((st.training_ram_bytes as f64 / 1e9 * 1000.0).round() / 1000.0),
    );
    out.insert(
        "inference_ram_gb".into(),
        Json::Num((st.inference_ram_bytes as f64 / 1e9 * 1000.0).round() / 1000.0),
    );
    println!("{}", Json::Obj(out).to_string_compact());
    Ok(())
}

fn cmd_build_buckets(args: &[String]) -> Result<(), String> {
    let fb: usize = get_arg(args, "--flop").or_else(|| get_arg(args, "--buckets")).and_then(|s| s.parse().ok()).unwrap_or(200);
    let tb: usize = get_arg(args, "--turn").or_else(|| get_arg(args, "--buckets")).and_then(|s| s.parse().ok()).unwrap_or(200);
    let rb: usize = get_arg(args, "--river").or_else(|| get_arg(args, "--buckets")).and_then(|s| s.parse().ok()).unwrap_or(200);
    let samples: usize = get_arg(args, "--samples").and_then(|s| s.parse().ok()).unwrap_or(40_000);
    let iters: usize = get_arg(args, "--kmeans-iters").and_then(|s| s.parse().ok()).unwrap_or(25);
    let seed: u64 = get_arg(args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(20261203);
    let threads: usize = get_arg(args, "--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|p| p.get()).unwrap_or(8));
    let out = get_arg(args, "--out").ok_or("missing --out PATH")?;

    let t0 = Instant::now();
    eprintln!(
        "[solver_v2] building buckets ({}/{}/{}) from {} samples/street, {} k-means iters on {} threads...",
        fb, tb, rb, samples, iters, threads
    );
    let abs = CardAbstraction::build(fb, tb, rb, samples, iters, seed, threads);
    abs.save(&out).map_err(|e| e.to_string())?;
    let dt = t0.elapsed().as_secs_f64();
    eprintln!("[solver_v2] saved {} in {:.2}s", out, dt);
    println!(
        "{{\"out\":\"{}\",\"flop\":{},\"turn\":{},\"river\":{},\"secs\":{:.3}}}",
        out.replace('\\', "\\\\"),
        fb,
        tb,
        rb,
        dt
    );
    Ok(())
}

fn load_or_default_abs(args: &[String], cfg: &SolverConfig) -> Result<CardAbstraction, String> {
    if let Some(p) = get_arg(args, "--buckets-file") {
        CardAbstraction::load(&p).map_err(|e| format!("failed to load buckets {}: {}", p, e))
    } else {
        Ok(CardAbstraction::fast_default(
            cfg.flop_buckets,
            cfg.turn_buckets,
            cfg.river_buckets,
        ))
    }
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let cfg = build_config_from_args(args)?;
    let abs = load_or_default_abs(args, &cfg)?;
    let bp = if let Some(ref ckpt) = get_arg(args, "--resume") {
        TrainingBlueprint::load_checkpoint(ckpt, abs)?
    } else {
        TrainingBlueprint::new(cfg.clone(), abs)
    };

    let mut params = TrainParams::default();
    if let Some(v) = get_arg(args, "--iters").and_then(|s| s.parse().ok()) { params.iterations = v; }
    if let Some(v) = get_arg(args, "--target-iters").and_then(|s| s.parse().ok()) { params.target_total_iters = Some(v); }
    if has_flag(args, "--no-final-ckpt") { params.skip_final_ckpt = true; }
    if let Some(v) = get_arg(args, "--threads").and_then(|s| s.parse().ok()) { params.num_threads = v; }
    if let Some(v) = get_arg(args, "--seed").and_then(|s| s.parse().ok()) { params.seed = v; }
    if let Some(v) = get_arg(args, "--batch").and_then(|s| s.parse().ok()) { params.batch_size = v; }
    if let Some(v) = get_arg(args, "--discount-every").and_then(|s| s.parse().ok()) { params.discount_interval = v; }
    if let Some(v) = get_arg(args, "--prune-warmup").and_then(|s| s.parse().ok()) { params.prune_warmup = v; }
    if let Some(v) = get_arg(args, "--ckpt") { params.checkpoint_path = Some(PathBuf::from(v)); }
    if let Some(v) = get_arg(args, "--ckpt-every").and_then(|s| s.parse().ok()) { params.checkpoint_interval = v; }
    if let Some(v) = get_arg(args, "--snap-dir") { params.snapshot_dir = Some(PathBuf::from(v)); }
    if let Some(v) = get_arg(args, "--snaps").and_then(|s| s.parse().ok()) { params.snapshot_count = v; }
    if let Some(v) = get_arg(args, "--opp-profile") {
        params.opp_profile = OpponentProfile::parse(&v)?;
        if get_arg(args, "--opp-mix").is_none() && params.opp_profile != OpponentProfile::Gto {
            params.opp_mix = 0.50;
        }
    }
    if let Some(v) = get_arg(args, "--opp-mix").and_then(|s| s.parse().ok()) {
        params.opp_mix = v;
    }

    let verbose = !has_flag(args, "--quiet");
    let rep = train(&bp, &params, verbose);

    if !params.skip_final_ckpt {
        if let Some(ref ckpt) = params.checkpoint_path {
            bp.save_checkpoint(ckpt).map_err(|e| e.to_string())?;
        }
    }

    if let Some(out_bp) = get_arg(args, "--out") {
        if rep.snapshots_saved.len() >= 2 {
            InferenceBlueprint::average_snapshots_streaming(
                &rep.snapshots_saved,
                PathBuf::from(&out_bp),
            )?;
        } else {
            bp.save_inference_streaming(&out_bp)
                .map_err(|e| e.to_string())?;
        }
        if verbose {
            eprintln!("[solver_v2] saved inference blueprint -> {}", out_bp);
        }
    }

    let mut out = BTreeMap::new();
    out.insert("iterations".into(), Json::Num(rep.total_iterations as f64));
    out.insert("elapsed_secs".into(), Json::Num((rep.elapsed_secs * 100.0).round() / 100.0));
    out.insert("deals_per_sec".into(), Json::Num(rep.iters_per_sec.round()));
    out.insert("training_ram_gb".into(), Json::Num((bp.tree.stats.training_ram_bytes as f64 / 1e9 * 1000.0).round() / 1000.0));
    out.insert("inference_ram_gb".into(), Json::Num((bp.tree.stats.inference_ram_bytes as f64 / 1e9 * 1000.0).round() / 1000.0));
    println!("{}", Json::Obj(out).to_string_compact());
    Ok(())
}

fn load_inference_bp(args: &[String]) -> Result<InferenceBlueprint, String> {
    let bp_path = get_arg(args, "--blueprint").ok_or("missing --blueprint PATH")?;
    let abs = if let Some(bkt) = get_arg(args, "--buckets-file") {
        CardAbstraction::load(&bkt).map_err(|e| format!("failed to load buckets {}: {}", bkt, e))?
    } else {
        // Peek config inside blueprint? Just load with placeholder then verify; better: fast_default(200,200,200)
        let fb: usize = get_arg(args, "--buckets").and_then(|s| s.parse().ok()).unwrap_or(200);
        CardAbstraction::fast_default(fb, fb, fb)
    };
    let use_mmap = !has_flag(args, "--no-mmap") && mmap::default_use_mmap();
    InferenceBlueprint::load_with_options(&bp_path, abs, use_mmap)
}

fn cmd_export_preflop(args: &[String]) -> Result<(), String> {
    let bp = load_inference_bp(args)?;
    let min_prob: f64 = get_arg(args, "--min-prob").and_then(|s| s.parse().ok()).unwrap_or(1e-5);
    let opp_profile = if let Some(v) = get_arg(args, "--opp-profile") {
        OpponentProfile::parse(&v)?
    } else {
        OpponentProfile::Gto
    };
    let opp_mix: f32 = get_arg(args, "--opp-mix")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| if opp_profile != OpponentProfile::Gto { 0.50 } else { 0.0 });
    let j = bp.export_preflop_json_with_profile(min_prob, opp_profile, opp_mix);
    if let Some(out) = get_arg(args, "--out") {
        std::fs::write(&out, j.to_string_compact()).map_err(|e| e.to_string())?;
        eprintln!("[solver_v2] exported preflop charts -> {}", out);
    } else {
        println!("{}", j.to_string_compact());
    }
    Ok(())
}

fn cmd_search(args: &[String]) -> Result<(), String> {
    let bp = if get_arg(args, "--blueprint").is_some() {
        Some(load_inference_bp(args)?)
    } else {
        None
    };
    let turn_net = if let Some(p) = get_arg(args, "--turn-net") {
        Some(turn_net::TurnValueNet::load(&p)?)
    } else {
        None
    };
    let req_str = if let Some(path) = get_arg(args, "--request") {
        std::fs::read_to_string(path).map_err(|e| e.to_string())?
    } else if let Some(inline) = get_arg(args, "--json") {
        inline
    } else {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf).map_err(|e| e.to_string())?;
        buf
    };
    let j = Json::parse(&req_str)?;
    let req = SearchRequest::from_json(&j)?;
    let res = run_search_with_net(&req, bp.as_ref(), turn_net.as_ref());
    println!("{}", res.to_json().to_string_compact());
    Ok(())
}

use std::io::Read;

fn cmd_serve(args: &[String]) -> Result<(), String> {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, Mutex};

    let bp = if get_arg(args, "--blueprint").is_some() {
        Some(load_inference_bp(args)?)
    } else {
        None
    };
    let turn_net = if let Some(p) = get_arg(args, "--turn-net") {
        Some(turn_net::TurnValueNet::load(&p)?)
    } else {
        None
    };
    let mut stdout = io::stdout();
    let mut cache = SearchCache::new(3);
    // Ready handshake line
    let turn_net_gpu = turn_net.as_ref().map_or(false, |n| n.has_gpu());
    let blueprint_mmap = bp.as_ref().map_or(false, |b| b.is_mapped());
    writeln!(
        stdout,
        "{{\"ready\":true,\"has_blueprint\":{},\"blueprint_mmap\":{},\"has_turn_net\":{},\"turn_net_gpu\":{}}}",
        bp.is_some(),
        blueprint_mmap,
        turn_net.is_some(),
        turn_net_gpu
    )
    .map_err(|e| e.to_string())?;
    stdout.flush().map_err(|e| e.to_string())?;

    // Background stdin reader so `{"cmd":"cancel","req_id":...}` interrupts an active solve in <30ms
    // without breaking the strict 1-request -> 1-response stdout framing.
    let queue = Arc::new((Mutex::new((VecDeque::<String>::new(), false)), Condvar::new()));
    let active_req_id = Arc::new(AtomicU64::new(0));
    {
        let q = Arc::clone(&queue);
        let active = Arc::clone(&active_req_id);
        std::thread::spawn(move || {
            let stdin = io::stdin();
            for line_res in stdin.lock().lines() {
                let Ok(line) = line_res else {
                    break;
                };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed.contains("\"cancel\"") {
                    if let Ok(j) = Json::parse(trimmed) {
                        if j.get("cmd").and_then(|v| v.as_str()) == Some("cancel") {
                            let cid = j.get("req_id").and_then(|v| v.as_usize()).unwrap_or(0) as u64;
                            let cur = active.load(Ordering::SeqCst);
                            if cid == 0 || (cur != 0 && cur == cid) {
                                search::set_search_cancelled(true);
                            }
                            continue;
                        }
                    }
                }
                let (lock, cvar) = &*q;
                let mut guard = lock.lock().unwrap();
                guard.0.push_back(trimmed.to_string());
                cvar.notify_one();
            }
            let (lock, cvar) = &*q;
            let mut guard = lock.lock().unwrap();
            guard.1 = true;
            cvar.notify_one();
        });
    }

    loop {
        let trimmed = {
            let (lock, cvar) = &*queue;
            let mut guard = lock.lock().unwrap();
            while guard.0.is_empty() && !guard.1 {
                guard = cvar.wait(guard).unwrap();
            }
            match guard.0.pop_front() {
                Some(s) => s,
                None => break,
            }
        };
        let resp = match Json::parse(&trimmed) {
            Ok(j) => {
                let cmd = j.get("cmd").and_then(|v| v.as_str()).unwrap_or("search");
                match cmd {
                    "ping" => "{\"ok\":true}".to_string(),
                    "quit" => {
                        let _ = writeln!(stdout, "{{\"ok\":true,\"bye\":true}}");
                        let _ = stdout.flush();
                        break;
                    }
                    "search" => {
                        let req_id = j.get("req_id").and_then(|v| v.as_usize()).unwrap_or(0) as u64;
                        match SearchRequest::from_json(&j) {
                            Ok(req) => {
                                search::set_search_cancelled(false);
                                active_req_id.store(req_id, Ordering::SeqCst);
                                let t0 = Instant::now();
                                let res = run_search_cached_with_net(
                                    &req,
                                    bp.as_ref(),
                                    turn_net.as_ref(),
                                    &mut cache,
                                );
                                active_req_id.store(0, Ordering::SeqCst);
                                let was_cancelled = search::is_search_cancelled();
                                search::set_search_cancelled(false);
                                if was_cancelled {
                                    format!(
                                        "{{\"cancelled\":true,\"req_id\":{},\"elapsed_ms\":{:.1}}}",
                                        req_id,
                                        t0.elapsed().as_secs_f64() * 1000.0
                                    )
                                } else {
                                    res.to_json().to_string_compact()
                                }
                            }
                            Err(e) => format!("{{\"error\":\"{}\"}}", e.replace('"', "'")),
                        }
                    }
                    "preflop" => match bp.as_ref() {
                        Some(b) => {
                            let min_p = j.get("min_prob").and_then(|v| v.as_f64()).unwrap_or(1e-5);
                            let opp_prof = j
                                .get("opp_profile")
                                .and_then(|v| v.as_str())
                                .and_then(|s| OpponentProfile::parse(s).ok())
                                .unwrap_or(OpponentProfile::Gto);
                            let opp_mix = j
                                .get("opp_mix")
                                .and_then(|v| v.as_f64())
                                .map(|v| v as f32)
                                .unwrap_or_else(|| if opp_prof != OpponentProfile::Gto { 0.50 } else { 0.0 });
                            b.export_preflop_json_with_profile(min_p, opp_prof, opp_mix).to_string_compact()
                        }
                        None => "{\"error\":\"no blueprint loaded\"}".to_string(),
                    },
                    other => format!("{{\"error\":\"unknown cmd '{}'\"}}", other),
                }
            }
            Err(e) => format!("{{\"error\":\"json parse error: {}\"}}", e.replace('"', "'")),
        };
        writeln!(stdout, "{}", resp).map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn cmd_match(args: &[String]) -> Result<(), String> {
    let bp = load_inference_bp(args)?;
    let n = bp.tree.config.num_players;
    let deals: usize = get_arg(args, "--deals").and_then(|s| s.parse().ok()).unwrap_or(5000);
    let seed: u64 = get_arg(args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(20261203);
    let threads: usize = get_arg(args, "--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|p| p.get()).unwrap_or(8));

    let agents = if let Some(spec) = get_arg(args, "--agents") {
        let mut v = Vec::new();
        for tok in spec.split(',') {
            v.push(AgentKind::parse(tok.trim())?);
        }
        if v.len() != n {
            return Err(format!("--agents needs {} entries, got {}", n, v.len()));
        }
        v
    } else {
        // Default: seat 0 = blueprint vs (N-1) random/tag mix
        let mut v = vec![AgentKind::Blueprint];
        for i in 1..n {
            v.push(if i % 2 == 1 { AgentKind::TightAggressive } else { AgentKind::AlwaysCallCheck });
        }
        v
    };

    let rep = run_match(&bp, &agents, deals, seed, threads);
    let mut m = BTreeMap::new();
    m.insert("hands".into(), Json::Num(rep.hands as f64));
    m.insert("num_players".into(), Json::Num(rep.num_players as f64));
    m.insert(
        "results".into(),
        Json::Arr(
            (0..n)
                .map(|i| {
                    let mut rm = BTreeMap::new();
                    rm.insert("agent".into(), Json::Str(rep.agents[i].clone()));
                    rm.insert("bb_per_100".into(), Json::Num((rep.bb_per_100[i] * 100.0).round() / 100.0));
                    rm.insert("se".into(), Json::Num((rep.se_bb_per_100[i] * 100.0).round() / 100.0));
                    Json::Obj(rm)
                })
                .collect(),
        ),
    );
    println!("{}", Json::Obj(m).to_string_compact());
    Ok(())
}

fn cmd_gen_turn_data(args: &[String]) -> Result<(), String> {
    let out_path = get_arg(args, "--out").ok_or("missing --out PATH")?;
    let eq_bins: usize = get_arg(args, "--eq-bins").and_then(|s| s.parse().ok()).unwrap_or(32);
    let samples: usize = get_arg(args, "--samples").and_then(|s| s.parse().ok()).unwrap_or(5000);
    let target_expl: f64 = get_arg(args, "--target-exploit").and_then(|s| s.parse().ok()).unwrap_or(0.35);
    let max_iters: u64 = get_arg(args, "--max-iters").and_then(|s| s.parse().ok()).unwrap_or(180);
    let seed: u64 = get_arg(args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(20261206);
    let threads: usize = get_arg(args, "--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|p| p.get()).unwrap_or(8));
    let verbose = !has_flag(args, "--quiet");

    let t0 = Instant::now();
    let ds = turn_net::generate_turn_dataset(
        eq_bins,
        samples,
        target_expl,
        max_iters,
        seed,
        threads,
        verbose,
    )?;
    if let Some(parent) = PathBuf::from(&out_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    ds.save(&out_path).map_err(|e| e.to_string())?;
    let dt = t0.elapsed().as_secs_f64();
    let avg_expl: f64 = if ds.samples.is_empty() {
        0.0
    } else {
        ds.samples.iter().map(|s| s.exploit_pct as f64).sum::<f64>() / ds.samples.len() as f64
    };
    let avg_wb: f64 = if ds.samples.is_empty() {
        0.0
    } else {
        ds.samples.iter().map(|s| s.within_bkt_mae as f64).sum::<f64>() / ds.samples.len() as f64
            * 100.0
    };
    let mut m = BTreeMap::new();
    m.insert("out".into(), Json::Str(out_path));
    m.insert("samples".into(), Json::Num(ds.samples.len() as f64));
    m.insert("num_buckets".into(), Json::Num(ds.num_buckets as f64));
    m.insert("avg_exploit_pct".into(), Json::Num((avg_expl * 1000.0).round() / 1000.0));
    m.insert("avg_within_bkt_mae_pct".into(), Json::Num((avg_wb * 1000.0).round() / 1000.0));
    m.insert("elapsed_secs".into(), Json::Num((dt * 100.0).round() / 100.0));
    println!("{}", Json::Obj(m).to_string_compact());
    Ok(())
}

fn cmd_gen_rebel_turn_data(args: &[String]) -> Result<(), String> {
    let net_path = get_arg(args, "--turn-net").ok_or("missing --turn-net PATH")?;
    let out_path = get_arg(args, "--out").ok_or("missing --out PATH")?;
    let samples: usize = get_arg(args, "--samples").and_then(|s| s.parse().ok()).unwrap_or(5000);
    let target_expl: f64 = get_arg(args, "--target-exploit").and_then(|s| s.parse().ok()).unwrap_or(0.30);
    let max_iters: u64 = get_arg(args, "--max-iters").and_then(|s| s.parse().ok()).unwrap_or(160);
    let seed: u64 = get_arg(args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(20261207);
    let threads: usize = get_arg(args, "--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|p| p.get()).unwrap_or(8));
    let verbose = !has_flag(args, "--quiet");

    let net = turn_net::TurnValueNet::load(&net_path)?;
    let t0 = Instant::now();
    let ds = turn_net::generate_rebel_turn_dataset(
        &net,
        samples,
        target_expl,
        max_iters,
        seed,
        threads,
        verbose,
    )?;
    if let Some(parent) = PathBuf::from(&out_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    ds.save(&out_path).map_err(|e| e.to_string())?;
    let dt = t0.elapsed().as_secs_f64();
    let avg_expl: f64 = if ds.samples.is_empty() {
        0.0
    } else {
        ds.samples.iter().map(|s| s.exploit_pct as f64).sum::<f64>() / ds.samples.len() as f64
    };
    let avg_wb: f64 = if ds.samples.is_empty() {
        0.0
    } else {
        ds.samples.iter().map(|s| s.within_bkt_mae as f64).sum::<f64>() / ds.samples.len() as f64
            * 100.0
    };
    let mut m = BTreeMap::new();
    m.insert("out".into(), Json::Str(out_path));
    m.insert("samples".into(), Json::Num(ds.samples.len() as f64));
    m.insert("num_buckets".into(), Json::Num(ds.num_buckets as f64));
    m.insert("avg_exploit_pct".into(), Json::Num((avg_expl * 1000.0).round() / 1000.0));
    m.insert("avg_within_bkt_mae_pct".into(), Json::Num((avg_wb * 1000.0).round() / 1000.0));
    m.insert("elapsed_secs".into(), Json::Num((dt * 100.0).round() / 100.0));
    println!("{}", Json::Obj(m).to_string_compact());
    Ok(())
}

fn cmd_train_turn_net(args: &[String]) -> Result<(), String> {
    let data_arg = get_arg(args, "--data").ok_or("missing --data PATH[,PATH2,...]")?;
    let out_path = get_arg(args, "--out").ok_or("missing --out PATH")?;
    let mut params = turn_net::TrainNetParams::default();
    if let Some(v) = get_arg(args, "--hidden").and_then(|s| s.parse().ok()) { params.hidden_dim = v; }
    if let Some(v) = get_arg(args, "--blocks").and_then(|s| s.parse().ok()) { params.num_blocks = v; }
    if let Some(v) = get_arg(args, "--epochs").and_then(|s| s.parse().ok()) { params.epochs = v; }
    if let Some(v) = get_arg(args, "--batch").and_then(|s| s.parse().ok()) { params.batch_size = v; }
    if let Some(v) = get_arg(args, "--lr").and_then(|s| s.parse().ok()) { params.lr = v; }
    if let Some(v) = get_arg(args, "--weight-decay").and_then(|s| s.parse().ok()) { params.weight_decay = v; }
    if let Some(v) = get_arg(args, "--val-frac").and_then(|s| s.parse().ok()) { params.val_frac = v; }
    if let Some(v) = get_arg(args, "--seed").and_then(|s| s.parse().ok()) { params.seed = v; }
    if let Some(v) = get_arg(args, "--threads").and_then(|s| s.parse().ok()) { params.num_threads = v; }
    let verbose = !has_flag(args, "--quiet");

    let paths: Vec<&str> = data_arg.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    if paths.is_empty() {
        return Err("empty --data list".into());
    }
    let mut ds = turn_net::TurnDataset::load(paths[0])?;
    for p in &paths[1..] {
        let extra = turn_net::TurnDataset::load(p)?;
        if extra.num_buckets != ds.num_buckets || extra.feat_dim != ds.feat_dim {
            return Err(format!("dataset {} bucket/feat mismatch with {}", p, paths[0]));
        }
        ds.samples.extend(extra.samples);
    }

    let (net, rep) = turn_net::train_turn_value_net(&ds, &params, verbose)?;
    if let Some(parent) = PathBuf::from(&out_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    net.save(&out_path).map_err(|e| e.to_string())?;
    let mut m = BTreeMap::new();
    m.insert("out".into(), Json::Str(out_path));
    m.insert("num_buckets".into(), Json::Num(net.num_buckets() as f64));
    m.insert("hidden_dim".into(), Json::Num(net.hidden_dim() as f64));
    m.insert("num_blocks".into(), Json::Num(net.num_blocks() as f64));
    m.insert("total_params".into(), Json::Num(net.total_params() as f64));
    m.insert("train_samples".into(), Json::Num(rep.train_samples as f64));
    m.insert("val_samples".into(), Json::Num(rep.val_samples as f64));
    m.insert("best_epoch".into(), Json::Num(rep.best_epoch as f64));
    m.insert("best_val_ev_mae_pct".into(), Json::Num((rep.best_val_ev_mae_pct * 1000.0).round() / 1000.0));
    m.insert("best_val_ev_rmse_pct".into(), Json::Num((rep.best_val_ev_rmse_pct * 1000.0).round() / 1000.0));
    m.insert("best_val_range_mae_pct".into(), Json::Num((rep.best_val_range_mae_pct * 1000.0).round() / 1000.0));
    m.insert("elapsed_secs".into(), Json::Num((rep.elapsed_secs * 100.0).round() / 100.0));
    println!("{}", Json::Obj(m).to_string_compact());
    Ok(())
}

fn cmd_eval_check() -> Result<(), String> {
    eval::init_tables();
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let nums: Result<Vec<u8>, _> = t.split_whitespace().map(|x| x.parse::<u8>()).collect();
        let c = nums.map_err(|e| e.to_string())?;
        if c.len() != 7 {
            return Err("expected 7 card ints per line".into());
        }
        let score = eval::evaluate7([c[0], c[1], c[2], c[3], c[4], c[5], c[6]]);
        writeln!(stdout, "{}", score).map_err(|e| e.to_string())?;
    }
    stdout.flush().map_err(|e| e.to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        usage();
        std::process::exit(1);
    }
    let sub = args[1].as_str();
    let rest = &args[2..];
    let res = match sub {
        "estimate" => cmd_estimate(rest),
        "build-buckets" => cmd_build_buckets(rest),
        "train" => cmd_train(rest),
        "export-preflop" => cmd_export_preflop(rest),
        "search" => cmd_search(rest),
        "serve" => cmd_serve(rest),
        "match" => cmd_match(rest),
        "gen-turn-data" => cmd_gen_turn_data(rest),
        "gen-rebel-turn-data" => cmd_gen_rebel_turn_data(rest),
        "train-turn-net" => cmd_train_turn_net(rest),
        "eval-check" => cmd_eval_check(),
        "-h" | "--help" | "help" => {
            usage();
            Ok(())
        }
        other => Err(format!("unknown subcommand '{}'", other)),
    };
    if let Err(e) = res {
        eprintln!("error: {}", e);
        std::process::exit(1);
    }
}
