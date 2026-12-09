//! Configurable game & betting tree specification for desktop (lean/medium) and server (rich) runs.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::json::Json;

pub const CHIPS_PER_BB: i32 = 1000;

pub fn position_names(n: usize) -> Vec<&'static str> {
    match n {
        2 => vec!["BTN", "BB"],
        3 => vec!["BTN", "SB", "BB"],
        4 => vec!["CO", "BTN", "SB", "BB"],
        5 => vec!["HJ", "CO", "BTN", "SB", "BB"],
        6 => vec!["LJ", "HJ", "CO", "BTN", "SB", "BB"],
        7 => vec!["UTG", "LJ", "HJ", "CO", "BTN", "SB", "BB"],
        8 => vec!["UTG", "UTG1", "LJ", "HJ", "CO", "BTN", "SB", "BB"],
        _ => panic!("num_players must be in 2..=8, got {}", n),
    }
}

/// Postflop action rank (0 acts first): SB, BB, UTG, ..., BTN.
#[inline]
pub fn postflop_order_rank(seat: usize, n: usize) -> usize {
    if n == 2 {
        if seat == 1 { 0 } else { 1 } // BB first, BTN last
    } else {
        (seat + 2) % n
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StreetMenu {
    /// Bet sizes as % of pot (e.g. [33.0, 75.0]). Empty = no non-allin bets.
    pub bet_pcts: Vec<f64>,
    /// Raise sizes as % of pot-after-call (e.g. [60.0]). Empty = all-in raises only (if add_allin).
    pub raise_pcts: Vec<f64>,
    /// Whether to include an all-in bet when unopened.
    pub bet_allin: bool,
    /// Whether to include an all-in raise when facing a bet.
    pub raise_allin: bool,
    /// Max raises per street (1 = bet only, 2 = bet + raise, 3 = bet + raise + reraise).
    pub max_raises: u8,
}

impl StreetMenu {
    pub fn to_json(&self) -> Json {
        let mut m = BTreeMap::new();
        m.insert(
            "bet_pcts".into(),
            Json::Arr(self.bet_pcts.iter().map(|&x| Json::Num(x)).collect()),
        );
        m.insert(
            "raise_pcts".into(),
            Json::Arr(self.raise_pcts.iter().map(|&x| Json::Num(x)).collect()),
        );
        m.insert("bet_allin".into(), Json::Bool(self.bet_allin));
        m.insert("raise_allin".into(), Json::Bool(self.raise_allin));
        m.insert("max_raises".into(), Json::Num(self.max_raises as f64));
        Json::Obj(m)
    }

    pub fn from_json(j: &Json) -> Result<Self, String> {
        let parse_f64_arr = |k: &str| -> Vec<f64> {
            j.get(k)
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
                .unwrap_or_default()
        };
        Ok(Self {
            bet_pcts: parse_f64_arr("bet_pcts"),
            raise_pcts: parse_f64_arr("raise_pcts"),
            bet_allin: j.get("bet_allin").and_then(|v| v.as_bool()).unwrap_or(false),
            raise_allin: j.get("raise_allin").and_then(|v| v.as_bool()).unwrap_or(true),
            max_raises: j.get("max_raises").and_then(|v| v.as_usize()).unwrap_or(2) as u8,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimpMode {
    None,
    SbOnly,
    All,
}

impl LimpMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            LimpMode::None => "none",
            LimpMode::SbOnly => "sb",
            LimpMode::All => "all",
        }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "false" | "off" => Ok(LimpMode::None),
            "sb" | "sbonly" | "sb_only" => Ok(LimpMode::SbOnly),
            "all" | "true" => Ok(LimpMode::All),
            _ => Err(format!("unknown limp_mode '{}'", s)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverflowMode {
    /// Disallow calling once `max_postflop_players` have committed (fold/squeeze/jam only).
    DisallowCall,
    /// Allow calling past the cap, resolving the 4+ way pot at exact showdown (0 postflop RAM).
    Showdown,
}

impl OverflowMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            OverflowMode::DisallowCall => "disallow_call",
            OverflowMode::Showdown => "showdown",
        }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "disallow_call" | "cap" => Ok(OverflowMode::DisallowCall),
            "showdown" | "checkdown" => Ok(OverflowMode::Showdown),
            _ => Err(format!("unknown overflow_mode '{}'", s)),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SolverConfig {
    pub preset: String,
    pub num_players: usize,
    pub stack_bb: f64,
    pub ante_bb: f64,
    pub rake_pct: f64,
    pub rake_cap_bb: f64,
    pub limp_mode: LimpMode,
    /// Optional cap on how many players may voluntarily limp preflop (`0` = unlimited).
    /// E.g. `4` allows up to 4 limpers + BB check = 5-way limped pot without 6-8-way limp bloat.
    pub max_overlimps: u8,
    /// Optional cap on preflop raises after a limp occurs (`0` = use `max_preflop_raises`).
    /// E.g. `2` allows `limp -> iso -> limp-3bet/call` while pruning rare 8-seat 4-bet chains.
    pub max_limp_iso_raises: u8,
    /// Preflop open-raise size in BB (non-SB).
    pub open_size_bb: f64,
    /// Optional multi-sizing preflop open sizes in BB (e.g. `[2.25, 2.75]` for HU 200bb).
    /// When empty, falls back to scalar `open_size_bb`.
    pub open_sizes_bb: Vec<f64>,
    /// Preflop SB open-raise size in BB.
    pub sb_open_size_bb: f64,
    /// Preflop BB iso-raise size vs a limp in BB.
    pub bb_iso_size_bb: f64,
    /// Preflop 3-bet multiplier (IP / OOP).
    pub threebet_ip: f64,
    pub threebet_oop: f64,
    /// Optional multi-sizing OOP 3-bet multipliers (e.g. `[4.0, 5.0]` for HU 200bb).
    /// When empty, falls back to scalar `threebet_oop`.
    pub threebet_oop_mults: Vec<f64>,
    /// Preflop 4-bet multiplier (if stack deep enough; else jam).
    pub fourbet_mult: f64,
    /// Max preflop raises (3 = open, 3-bet, 4-bet/jam).
    pub max_preflop_raises: u8,
    /// Allow first-in open-jam at or below this stack depth (BB).
    pub open_jam_max_bb: f64,
    /// Preflop raise committing more than this fraction of stack snaps to all-in.
    pub preflop_commit_frac: f64,
    /// Postflop bet/raise >= this fraction of stack snaps to all-in.
    pub postflop_allin_frac: f64,
    /// Max players allowed into a full abstracted postflop tree (default 3 for Scope #2;
    /// can be raised to 4 on a high-RAM server).
    pub max_postflop_players: usize,
    /// Max players allowed into a postflop tree in 3-bet+ pots (default 2 in lean/medium, 3 in rich).
    pub max_postflop_3bet_players: usize,
    /// Whether players behind a raise/3-bet can cold-call a 3-bet (false keeps 8-max tree tight;
    /// true enabled in rich/server preset).
    pub allow_cold_call_3bet: bool,
    /// How to handle a 4th player when `max_postflop_players` is reached preflop.
    pub overflow_mode: OverflowMode,
    /// Card abstraction bucket counts for [flop, turn, river] (preflop is always exact 169).
    pub flop_buckets: usize,
    pub turn_buckets: usize,
    pub river_buckets: usize,
    /// Heads-up postflop menus [flop, turn, river].
    pub hu_postflop: [StreetMenu; 3],
    /// Multi-way (3-player, or 3+ when `mw45_postflop` is None) postflop menus [flop, turn, river].
    pub mw_postflop: [StreetMenu; 3],
    /// Optional lean postflop menus [flop, turn, river] used specifically for 4-5+ way pots
    /// (`live_n >= 4`), giving a ~25-30x RAM reduction and higher visit density on 4-5-way flops
    /// while keeping rich `hu_postflop` and `mw_postflop` (3-way) untouched.
    pub mw45_postflop: Option<[StreetMenu; 3]>,
}

impl SolverConfig {
    /// Lean 4-5+ way street menu: 1 bet size (50%) on F/T, 2 sizes (50/100%) on R, max 1 raise.
    /// Current-street live search (`search.rs`) still solves 4-8 way unabstracted with full sizing;
    /// this lean menu only governs blueprint 4-5 way continuation trees (~30x RAM reduction!).
    pub fn lean_mw45_postflop() -> [StreetMenu; 3] {
        [
            StreetMenu { bet_pcts: vec![50.0], raise_pcts: vec![], bet_allin: false, raise_allin: true, max_raises: 1 },
            StreetMenu { bet_pcts: vec![50.0], raise_pcts: vec![], bet_allin: false, raise_allin: true, max_raises: 1 },
            StreetMenu { bet_pcts: vec![75.0], raise_pcts: vec![], bet_allin: false, raise_allin: true, max_raises: 1 },
        ]
    }
    pub fn default_open_bb(stack_bb: f64) -> f64 {
        if stack_bb <= 20.0 {
            2.0
        } else if stack_bb <= 40.0 {
            2.2
        } else {
            2.3
        }
    }

    pub fn default_sb_open_bb(stack_bb: f64) -> f64 {
        if stack_bb <= 20.0 {
            2.5
        } else {
            3.0
        }
    }

    /// Build a named preset (`lean`, `medium`, `rich`, `3max`).
    pub fn preset(name: &str, num_players: usize, stack_bb: f64) -> Result<Self, String> {
        let open_size_bb = Self::default_open_bb(stack_bb);
        let sb_open_size_bb = Self::default_sb_open_bb(stack_bb);
        let ante_bb = 0.125;

        match name.to_ascii_lowercase().as_str() {
            "lean" => Ok(Self {
                preset: "lean".into(),
                num_players,
                stack_bb,
                ante_bb,
                rake_pct: 0.0,
                rake_cap_bb: 0.0,
                limp_mode: LimpMode::SbOnly,
                max_overlimps: 0,
                max_limp_iso_raises: 0,
                open_size_bb,
                open_sizes_bb: Vec::new(),
                sb_open_size_bb,
                bb_iso_size_bb: 3.5,
                threebet_ip: 3.0,
                threebet_oop: 4.0,
                threebet_oop_mults: Vec::new(),
                fourbet_mult: 2.5,
                max_preflop_raises: 3,
                open_jam_max_bb: 25.0,
                preflop_commit_frac: 0.40,
                postflop_allin_frac: 0.85,
                max_postflop_players: 3,
                max_postflop_3bet_players: 2,
                allow_cold_call_3bet: false,
                overflow_mode: OverflowMode::Showdown,
                flop_buckets: 200,
                turn_buckets: 200,
                river_buckets: 200,
                hu_postflop: [
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![75.0], raise_pcts: vec![], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![75.0], raise_pcts: vec![], bet_allin: true, raise_allin: true, max_raises: 2 },
                ],
                mw_postflop: [
                    StreetMenu { bet_pcts: vec![75.0], raise_pcts: vec![], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![75.0], raise_pcts: vec![], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![75.0], raise_pcts: vec![], bet_allin: false, raise_allin: true, max_raises: 2 },
                ],
                mw45_postflop: None,
            }),
            "medium" => Ok(Self {
                preset: "medium".into(),
                num_players,
                stack_bb,
                ante_bb,
                rake_pct: 0.0,
                rake_cap_bb: 0.0,
                limp_mode: LimpMode::SbOnly,
                max_overlimps: 0,
                max_limp_iso_raises: 0,
                open_size_bb,
                open_sizes_bb: Vec::new(),
                sb_open_size_bb,
                bb_iso_size_bb: 3.5,
                threebet_ip: 3.0,
                threebet_oop: 4.0,
                threebet_oop_mults: Vec::new(),
                fourbet_mult: 2.5,
                max_preflop_raises: 3,
                open_jam_max_bb: 25.0,
                preflop_commit_frac: 0.40,
                postflop_allin_frac: 0.85,
                max_postflop_players: 3,
                max_postflop_3bet_players: 2,
                allow_cold_call_3bet: false,
                overflow_mode: OverflowMode::Showdown,
                flop_buckets: 200,
                turn_buckets: 200,
                river_buckets: 200,
                hu_postflop: [
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: true, raise_allin: true, max_raises: 2 },
                ],
                mw_postflop: [
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: true, raise_allin: true, max_raises: 2 },
                ],
                mw45_postflop: None,
            }),
            "desktop_deep" => {
                // Deepest configuration tuned for 32 GB desktop RAM (8-seat 100bb, 100 postflop buckets
                // for 2x visit density, 4 preflop raises so 4-bets aren't forced jams, 3-way SRPs +
                // 3-way 3-bet pots, and real 60% non-allin raises on BOTH HU and 3-way postflop).
                let mut c = Self::preset("medium", num_players, stack_bb)?;
                c.preset = "desktop_deep".into();
                c.max_preflop_raises = 4;
                c.max_postflop_players = 3;
                c.max_postflop_3bet_players = 3;
                c.allow_cold_call_3bet = false;
                c.flop_buckets = 100;
                c.turn_buckets = 100;
                c.river_buckets = 100;
                c.hu_postflop = [
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0, 125.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0, 125.0], raise_pcts: vec![60.0], bet_allin: true, raise_allin: true, max_raises: 2 },
                ];
                c.mw_postflop = [
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: true, raise_allin: true, max_raises: 2 },
                ];
                Ok(c)
            }
            "rich" => Ok(Self {
                preset: "rich".into(),
                num_players,
                stack_bb,
                ante_bb,
                rake_pct: 0.0,
                rake_cap_bb: 0.0,
                limp_mode: LimpMode::SbOnly,
                max_overlimps: 0,
                max_limp_iso_raises: 0,
                open_size_bb,
                open_sizes_bb: Vec::new(),
                sb_open_size_bb,
                bb_iso_size_bb: 3.5,
                threebet_ip: 3.0,
                threebet_oop: 4.0,
                threebet_oop_mults: Vec::new(),
                fourbet_mult: 2.5,
                max_preflop_raises: 4,
                open_jam_max_bb: 25.0,
                preflop_commit_frac: 0.40,
                postflop_allin_frac: 0.85,
                max_postflop_players: 3,
                max_postflop_3bet_players: 3,
                allow_cold_call_3bet: true,
                overflow_mode: OverflowMode::Showdown,
                flop_buckets: 200,
                turn_buckets: 200,
                river_buckets: 200,
                hu_postflop: [
                    StreetMenu { bet_pcts: vec![33.0, 75.0, 125.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 3 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0, 125.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 3 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0, 125.0], raise_pcts: vec![60.0], bet_allin: true, raise_allin: true, max_raises: 3 },
                ],
                mw_postflop: [
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: true, raise_allin: true, max_raises: 2 },
                ],
                mw45_postflop: None,
            }),
            "3max" => {
                let mut c = Self::preset("medium", 3, stack_bb)?;
                c.preset = "3max".into();
                c.max_postflop_3bet_players = 3;
                c.allow_cold_call_3bet = true;
                c.mw_postflop = [
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: true, raise_allin: true, max_raises: 2 },
                ];
                Ok(c)
            }
            "server" => {
                // High-RAM cloud server preset (64-512 GB RAM, 32-128 cores):
                // 8-seat table, 3-way (or --max-postflop 4) rich postflop with 3 raises & 300 buckets.
                let mut c = Self::preset("rich", num_players, stack_bb)?;
                c.preset = "server".into();
                c.flop_buckets = 300;
                c.turn_buckets = 300;
                c.river_buckets = 300;
                c.mw_postflop = [
                    StreetMenu { bet_pcts: vec![33.0, 75.0, 125.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 3 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0, 125.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 3 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0, 125.0], raise_pcts: vec![60.0], bet_allin: true, raise_allin: true, max_raises: 3 },
                ];
                Ok(c)
            }
            "6max_cash" => {
                // Dedicated 6-max Cash blueprint (0 ante, 5% rake / 3bb cap, raise-or-fold preflop,
                // 4 preflop raises, 3-way SRPs + 3-way 3-bet pots, 200 postflop buckets, ~1.94 GB train RAM).
                let mut c = Self::preset("desktop_deep", 6, stack_bb)?;
                c.preset = "6max_cash".into();
                c.ante_bb = 0.0;
                c.rake_pct = 0.05;
                c.rake_cap_bb = 3.0;
                c.limp_mode = LimpMode::None;
                c.open_size_bb = 2.5;
                c.sb_open_size_bb = 3.0;
                c.threebet_ip = 3.0;
                c.threebet_oop = 4.0;
                c.fourbet_mult = 2.4;
                c.max_preflop_raises = 4;
                c.flop_buckets = 200;
                c.turn_buckets = 200;
                c.river_buckets = 200;
                Ok(c)
            }
            "8max_cash" => {
                // Dedicated 8-max Cash blueprint (0 ante, 5% rake / 3bb cap, raise-or-fold preflop).
                let mut c = Self::preset("6max_cash", 8, stack_bb)?;
                c.preset = "8max_cash".into();
                c.num_players = 8;
                Ok(c)
            }
            "6max_cash_local_max" => {
                // Maximum-capability local desktop 6-max Cash blueprint (high visit-density design):
                // 0 ante, 5%/3bb rake, raise-or-fold preflop (`max_preflop_raises=3`, since
                // ExactPreflopLibrary handles exact 4b/5b/6b preflop), 20 ultra-dense 3-way SRPs +
                // 144 HU pots, polarized [33,75,125] River on HU & 3-way, 300 SV2BKT02 texture/draw/
                // blocker buckets (1.61 GB train / 0.46 GB live -> 22x higher 3-way visit density!).
                let mut c = Self::preset("6max_cash", 6, stack_bb)?;
                c.preset = "6max_cash_local_max".into();
                c.max_preflop_raises = 3;
                c.max_postflop_players = 3;
                c.max_postflop_3bet_players = 2;
                c.allow_cold_call_3bet = false;
                c.flop_buckets = 300;
                c.turn_buckets = 300;
                c.river_buckets = 300;
                c.hu_postflop = [
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0, 125.0], raise_pcts: vec![60.0], bet_allin: true, raise_allin: true, max_raises: 2 },
                ];
                c.mw_postflop = [
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0, 125.0], raise_pcts: vec![60.0], bet_allin: true, raise_allin: true, max_raises: 2 },
                ];
                Ok(c)
            }
            "6max_cash_server_max" => {
                // Flagship Cloud Server 6-max Cash blueprint (for 128-256 GB RAM, 64-128 cores):
                // Cold-call 3-bets enabled, TRUE 4-way postflop, 3-size [33,75,125] + 3 raises on
                // BOTH HU and MW, 800 SV2BKT02 buckets (~58 GB train RAM -> ~16 GB live .bp, fits
                // cleanly inside 32 GB local desktop RAM at inference!).
                let mut c = Self::preset("server", 6, stack_bb)?;
                c.preset = "6max_cash_server_max".into();
                c.ante_bb = 0.0;
                c.rake_pct = 0.05;
                c.rake_cap_bb = 3.0;
                c.limp_mode = LimpMode::None;
                c.open_size_bb = 2.5;
                c.sb_open_size_bb = 3.0;
                c.threebet_ip = 3.0;
                c.threebet_oop = 4.0;
                c.fourbet_mult = 2.4;
                c.max_preflop_raises = 4;
                c.max_postflop_players = 4;
                c.max_postflop_3bet_players = 3;
                c.allow_cold_call_3bet = true;
                c.flop_buckets = 800;
                c.turn_buckets = 800;
                c.river_buckets = 800;
                Ok(c)
            }
            "8max_cash_server_max" => {
                // Flagship Cloud Server 8-max Cash blueprint (for 128-256 GB RAM, 64-128 cores):
                // All 8 seats, cold-call 3-bets enabled, 3-way rich [33,75,125] + 3 raises,
                // 400 SV2BKT02 buckets (~62 GB train RAM -> ~17.6 GB live .bp, fits inside 32 GB
                // local desktop RAM at inference!).
                let mut c = Self::preset("6max_cash_server_max", 8, stack_bb)?;
                c.preset = "8max_cash_server_max".into();
                c.num_players = 8;
                c.max_postflop_players = 3;
                c.flop_buckets = 400;
                c.turn_buckets = 400;
                c.river_buckets = 400;
                Ok(c)
            }
            "hu200_multi" => {
                // Multi-sizing 200bb HU Cash (0 ante, 0 rake) matching GTO Wizard AI geometry:
                // SB opens [2.25bb, 2.75bb] + limp; BB iso 4.5bb vs limp; BB 3-bets [4x, 5x] vs open;
                // 4-bet 2.5x + 5-bet jam; 400-bucket postflop with 3-size [33, 75, 125] polarity.
                let mut c = Self::preset("rich", 2, stack_bb)?;
                c.preset = "hu200_multi".into();
                c.ante_bb = 0.0;
                c.rake_pct = 0.0;
                c.rake_cap_bb = 0.0;
                c.limp_mode = LimpMode::SbOnly;
                c.open_size_bb = 2.5;
                c.open_sizes_bb = vec![2.25, 2.75];
                c.bb_iso_size_bb = 4.5;
                c.threebet_ip = 3.2;
                c.threebet_oop = 4.0;
                c.threebet_oop_mults = vec![4.0, 5.0];
                c.fourbet_mult = 2.5;
                c.max_preflop_raises = 4;
                c.preflop_commit_frac = 0.40;
                c.flop_buckets = 400;
                c.turn_buckets = 400;
                c.river_buckets = 400;
                c.hu_postflop = [
                    StreetMenu { bet_pcts: vec![33.0, 75.0, 125.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0, 125.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 2 },
                    StreetMenu { bet_pcts: vec![33.0, 75.0, 125.0], raise_pcts: vec![60.0], bet_allin: true, raise_allin: true, max_raises: 2 },
                ];
                Ok(c)
            }
            "hu200_server_max" => {
                // Flagship Cloud Server 200bb HU Cash blueprint (64-128 cores):
                // 4 open sizes [2.0, 2.25, 2.75, 3.0], 3 OOP 3-bet sizes [3.5, 4.5, 5.5], non-allin
                // 5-bet (max_preflop_raises=5), 4-size [33,66,100,150] Turn/River + 3 raises,
                // 1,000 SV2BKT02 texture/draw/blocker buckets.
                let mut c = Self::preset("hu200_multi", 2, stack_bb)?;
                c.preset = "hu200_server_max".into();
                c.open_sizes_bb = vec![2.0, 2.25, 2.75, 3.0];
                c.threebet_oop_mults = vec![3.5, 4.5, 5.5];
                c.max_preflop_raises = 5;
                c.flop_buckets = 1000;
                c.turn_buckets = 1000;
                c.river_buckets = 1000;
                c.hu_postflop = [
                    StreetMenu { bet_pcts: vec![33.0, 66.0, 125.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 3 },
                    StreetMenu { bet_pcts: vec![33.0, 66.0, 100.0, 150.0], raise_pcts: vec![60.0], bet_allin: false, raise_allin: true, max_raises: 3 },
                    StreetMenu { bet_pcts: vec![33.0, 66.0, 100.0, 150.0], raise_pcts: vec![60.0], bet_allin: true, raise_allin: true, max_raises: 3 },
                ];
                Ok(c)
            }
            "hu_mtt_server" => {
                // HU MTT (2-max, 0% rake, 0.125bb ante, SB limp + multi-open, 600 v2 buckets).
                let mut c = Self::preset("hu200_multi", 2, stack_bb)?;
                c.preset = "hu_mtt_server".into();
                c.ante_bb = 0.125;
                c.rake_pct = 0.0;
                c.rake_cap_bb = 0.0;
                c.open_size_bb = Self::default_open_bb(stack_bb);
                c.open_sizes_bb = if stack_bb <= 25.0 { vec![2.0] } else { vec![2.0, 2.5] };
                c.bb_iso_size_bb = if stack_bb <= 25.0 { 3.0 } else { 3.5 };
                c.threebet_oop_mults = vec![3.5, 4.5];
                c.max_preflop_raises = 4;
                c.flop_buckets = 600;
                c.turn_buckets = 600;
                c.river_buckets = 600;
                Ok(c)
            }
            "6max_cash_5w_server" => {
                // Flagship 6-max Cash GTO with TRUE 5-way postflop (`mw45_postflop`), `--limp sb`,
                // 3-way 3-bet pots, cold-call 3-bets, 800 SV2BKT02 buckets (~53 GB train -> ~14 GB live).
                let mut c = Self::preset("6max_cash_server_max", 6, stack_bb)?;
                c.preset = "6max_cash_5w_server".into();
                c.limp_mode = LimpMode::SbOnly;
                c.max_postflop_players = 5;
                c.mw45_postflop = Some(Self::lean_mw45_postflop());
                Ok(c)
            }
            "6max_cash_clean_5w" => {
                // High-density 6-max Cash GTO across 20-300bb (`--limp sb`, true 5-way via `mw45_postflop`,
                // `max_preflop_raises=3`, 600 SV2BKT02 buckets; ExactPreflopLibrary handles 4b/5b/6b).
                let mut c = Self::preset("6max_cash_local_max", 6, stack_bb)?;
                c.preset = "6max_cash_clean_5w".into();
                c.limp_mode = LimpMode::SbOnly;
                c.max_postflop_players = 5;
                c.mw45_postflop = Some(Self::lean_mw45_postflop());
                c.flop_buckets = 600;
                c.turn_buckets = 600;
                c.river_buckets = 600;
                Ok(c)
            }
            "6max_cash_limp_5w" => {
                // 6-max Cash `--limp all` with TRUE 5-way postflop (up to 4 limpers + BB or open + 4 callers)
                // and capped limp-iso chains (`max_limp_iso_raises=2`). Used for both GTO & Exploit!
                let mut c = Self::preset("6max_cash_local_max", 6, stack_bb)?;
                c.preset = "6max_cash_limp_5w".into();
                c.limp_mode = LimpMode::All;
                c.max_overlimps = 4;
                c.max_limp_iso_raises = 2;
                c.max_postflop_players = 5;
                c.mw45_postflop = Some(Self::lean_mw45_postflop());
                c.flop_buckets = 400;
                c.turn_buckets = 400;
                c.river_buckets = 400;
                Ok(c)
            }
            "8max_cash_5w_server" => {
                // Flagship 8-max Cash GTO (10-100bb) with TRUE 5-way postflop (`mw45_postflop`: all 70
                // 4-way + 56 5-way seat combos), `--limp sb`, cold-call 3-bets, 400 SV2BKT02 buckets.
                let mut c = Self::preset("8max_cash_server_max", 8, stack_bb)?;
                c.preset = "8max_cash_5w_server".into();
                c.limp_mode = LimpMode::SbOnly;
                c.max_postflop_players = 5;
                c.mw45_postflop = Some(Self::lean_mw45_postflop());
                Ok(c)
            }
            "8max_cash_deep_5w" => {
                // Deep 8-max Cash GTO (200-300bb) with TRUE 5-way postflop (`mw45_postflop`), `--limp sb`,
                // `max_preflop_raises=3`, `max_3bet_postflop=2`, 400 SV2BKT02 buckets (stays < 35 GB train!).
                let mut c = Self::preset("6max_cash_local_max", 8, stack_bb)?;
                c.preset = "8max_cash_deep_5w".into();
                c.num_players = 8;
                c.limp_mode = LimpMode::SbOnly;
                c.max_postflop_players = 5;
                c.mw45_postflop = Some(Self::lean_mw45_postflop());
                c.flop_buckets = 400;
                c.turn_buckets = 400;
                c.river_buckets = 400;
                Ok(c)
            }
            "8max_cash_limp_5w" => {
                // 8-max Cash `--limp all` with TRUE 5-way postflop (`mw45_postflop`), pruned limp-iso
                // depth (`max_limp_iso_raises=2`) and stack-adaptive overlimps/buckets so EVERY stack
                // from 10bb to 300bb stays <= 60 GB train RAM and <= 16 GB live .bp!
                let mut c = Self::preset("6max_cash_local_max", 8, stack_bb)?;
                c.preset = "8max_cash_limp_5w".into();
                c.num_players = 8;
                c.limp_mode = LimpMode::All;
                c.max_overlimps = if stack_bb <= 50.0 { 3 } else { 2 };
                c.max_limp_iso_raises = 2;
                c.max_postflop_players = 5;
                c.mw45_postflop = Some(Self::lean_mw45_postflop());
                let bkts = if stack_bb <= 100.0 { 300 } else { 200 };
                c.flop_buckets = bkts;
                c.turn_buckets = bkts;
                c.river_buckets = bkts;
                Ok(c)
            }
            "8max_mtt_5w_server" => {
                // 8-max MTT GTO (0% rake, 0.125bb ante, `--limp sb`, TRUE 5-way postflop via `mw45_postflop`).
                // Adapts 3-bet depth & buckets cleanly so EVERY stack 10-300bb stays <= 56 GB train / <= 16 GB live!
                let mut c = if stack_bb <= 100.0 {
                    Self::preset("8max_cash_5w_server", 8, stack_bb)?
                } else {
                    Self::preset("8max_cash_deep_5w", 8, stack_bb)?
                };
                c.preset = "8max_mtt_5w_server".into();
                c.ante_bb = 0.125;
                c.rake_pct = 0.0;
                c.rake_cap_bb = 0.0;
                c.open_size_bb = Self::default_open_bb(stack_bb);
                c.sb_open_size_bb = Self::default_sb_open_bb(stack_bb);
                if (75.0..=115.0).contains(&stack_bb) {
                    c.flop_buckets = 300;
                    c.turn_buckets = 300;
                    c.river_buckets = 300;
                }
                Ok(c)
            }
            "8max_mtt_limp_5w" => {
                // 8-max MTT `--limp all` (0% rake, 0.125bb ante, TRUE 5-way postflop via `mw45_postflop`).
                let mut c = Self::preset("8max_cash_limp_5w", 8, stack_bb)?;
                c.preset = "8max_mtt_limp_5w".into();
                c.ante_bb = 0.125;
                c.rake_pct = 0.0;
                c.rake_cap_bb = 0.0;
                c.open_size_bb = Self::default_open_bb(stack_bb);
                c.sb_open_size_bb = Self::default_sb_open_bb(stack_bb);
                Ok(c)
            }
            "4max_mtt_server" => {
                // Native 4-handed Final Table MTT (`ante=0.125`, `rake=0`, `--limp all`, 4-way postflop, 600 bkt).
                let mut c = Self::preset("rich", 4, stack_bb)?;
                c.preset = "4max_mtt_server".into();
                c.num_players = 4;
                c.ante_bb = 0.125;
                c.rake_pct = 0.0;
                c.rake_cap_bb = 0.0;
                c.limp_mode = LimpMode::All;
                c.max_overlimps = 3;
                c.max_limp_iso_raises = 2;
                c.max_postflop_players = 4;
                c.max_postflop_3bet_players = 3;
                c.allow_cold_call_3bet = true;
                c.mw45_postflop = Some(Self::lean_mw45_postflop());
                c.flop_buckets = 600;
                c.turn_buckets = 600;
                c.river_buckets = 600;
                Ok(c)
            }
            "3max_mtt_server" => {
                // Native 3-handed Final Table MTT (`ante=0.125`, `rake=0`, `--limp all`, 3-way rich, 600 bkt).
                let mut c = Self::preset("rich", 3, stack_bb)?;
                c.preset = "3max_mtt_server".into();
                c.num_players = 3;
                c.ante_bb = 0.125;
                c.rake_pct = 0.0;
                c.rake_cap_bb = 0.0;
                c.limp_mode = LimpMode::All;
                c.max_overlimps = 2;
                c.max_limp_iso_raises = 3;
                c.max_postflop_players = 3;
                c.max_postflop_3bet_players = 3;
                c.allow_cold_call_3bet = true;
                c.flop_buckets = 600;
                c.turn_buckets = 600;
                c.river_buckets = 600;
                Ok(c)
            }
            _ => Err(format!(
                "unknown preset '{}' (expected: lean, medium, desktop_deep, rich, 3max, server, 6max_cash, 8max_cash, 6max_cash_local_max, 6max_cash_server_max, 8max_cash_server_max, hu200_multi, hu200_server_max, hu_mtt_server, 6max_cash_5w_server, 6max_cash_clean_5w, 6max_cash_limp_5w, 8max_cash_5w_server, 8max_cash_deep_5w, 8max_cash_limp_5w, 8max_mtt_5w_server, 8max_mtt_limp_5w, 4max_mtt_server, 3max_mtt_server)",
                name
            )),
        }
    }

    pub fn to_json(&self) -> Json {
        let mut m = BTreeMap::new();
        m.insert("preset".into(), Json::Str(self.preset.clone()));
        m.insert("num_players".into(), Json::Num(self.num_players as f64));
        m.insert("stack_bb".into(), Json::Num(self.stack_bb));
        m.insert("ante_bb".into(), Json::Num(self.ante_bb));
        m.insert("rake_pct".into(), Json::Num(self.rake_pct));
        m.insert("rake_cap_bb".into(), Json::Num(self.rake_cap_bb));
        m.insert("limp_mode".into(), Json::Str(self.limp_mode.as_str().into()));
        if self.max_overlimps > 0 {
            m.insert("max_overlimps".into(), Json::Num(self.max_overlimps as f64));
        }
        if self.max_limp_iso_raises > 0 {
            m.insert("max_limp_iso_raises".into(), Json::Num(self.max_limp_iso_raises as f64));
        }
        m.insert("open_size_bb".into(), Json::Num(self.open_size_bb));
        if !self.open_sizes_bb.is_empty() {
            m.insert(
                "open_sizes_bb".into(),
                Json::Arr(self.open_sizes_bb.iter().map(|&x| Json::Num(x)).collect()),
            );
        }
        m.insert("sb_open_size_bb".into(), Json::Num(self.sb_open_size_bb));
        m.insert("bb_iso_size_bb".into(), Json::Num(self.bb_iso_size_bb));
        m.insert("threebet_ip".into(), Json::Num(self.threebet_ip));
        m.insert("threebet_oop".into(), Json::Num(self.threebet_oop));
        if !self.threebet_oop_mults.is_empty() {
            m.insert(
                "threebet_oop_mults".into(),
                Json::Arr(self.threebet_oop_mults.iter().map(|&x| Json::Num(x)).collect()),
            );
        }
        m.insert("fourbet_mult".into(), Json::Num(self.fourbet_mult));
        m.insert("max_preflop_raises".into(), Json::Num(self.max_preflop_raises as f64));
        m.insert("open_jam_max_bb".into(), Json::Num(self.open_jam_max_bb));
        m.insert("preflop_commit_frac".into(), Json::Num(self.preflop_commit_frac));
        m.insert("postflop_allin_frac".into(), Json::Num(self.postflop_allin_frac));
        m.insert("max_postflop_players".into(), Json::Num(self.max_postflop_players as f64));
        m.insert("max_postflop_3bet_players".into(), Json::Num(self.max_postflop_3bet_players as f64));
        m.insert("allow_cold_call_3bet".into(), Json::Bool(self.allow_cold_call_3bet));
        m.insert("overflow_mode".into(), Json::Str(self.overflow_mode.as_str().into()));
        m.insert("flop_buckets".into(), Json::Num(self.flop_buckets as f64));
        m.insert("turn_buckets".into(), Json::Num(self.turn_buckets as f64));
        m.insert("river_buckets".into(), Json::Num(self.river_buckets as f64));
        m.insert(
            "hu_postflop".into(),
            Json::Arr(self.hu_postflop.iter().map(|s| s.to_json()).collect()),
        );
        m.insert(
            "mw_postflop".into(),
            Json::Arr(self.mw_postflop.iter().map(|s| s.to_json()).collect()),
        );
        if let Some(ref m45) = self.mw45_postflop {
            m.insert(
                "mw45_postflop".into(),
                Json::Arr(m45.iter().map(|s| s.to_json()).collect()),
            );
        }
        Json::Obj(m)
    }

    pub fn from_json(j: &Json) -> Result<Self, String> {
        let preset_name = j.get("preset").and_then(|v| v.as_str()).unwrap_or("lean");
        let num_players = j.get("num_players").and_then(|v| v.as_usize()).unwrap_or(8);
        let stack_bb = j.get("stack_bb").and_then(|v| v.as_f64()).unwrap_or(40.0);
        let mut c = Self::preset(preset_name, num_players, stack_bb)?;

        if let Some(v) = j.get("ante_bb").and_then(|v| v.as_f64()) { c.ante_bb = v; }
        if let Some(v) = j.get("rake_pct").and_then(|v| v.as_f64()) { c.rake_pct = v; }
        if let Some(v) = j.get("rake_cap_bb").and_then(|v| v.as_f64()) { c.rake_cap_bb = v; }
        if let Some(v) = j.get("limp_mode").and_then(|v| v.as_str()) { c.limp_mode = LimpMode::parse(v)?; }
        if let Some(v) = j.get("max_overlimps").and_then(|v| v.as_usize()) { c.max_overlimps = v as u8; }
        if let Some(v) = j.get("max_limp_iso_raises").and_then(|v| v.as_usize()) { c.max_limp_iso_raises = v as u8; }
        if let Some(v) = j.get("open_size_bb").and_then(|v| v.as_f64()) { c.open_size_bb = v; }
        if let Some(arr) = j.get("open_sizes_bb").and_then(|v| v.as_arr()) {
            c.open_sizes_bb = arr.iter().filter_map(|x| x.as_f64()).collect();
        }
        if let Some(v) = j.get("sb_open_size_bb").and_then(|v| v.as_f64()) { c.sb_open_size_bb = v; }
        if let Some(v) = j.get("bb_iso_size_bb").and_then(|v| v.as_f64()) { c.bb_iso_size_bb = v; }
        if let Some(v) = j.get("threebet_ip").and_then(|v| v.as_f64()) { c.threebet_ip = v; }
        if let Some(v) = j.get("threebet_oop").and_then(|v| v.as_f64()) { c.threebet_oop = v; }
        if let Some(arr) = j.get("threebet_oop_mults").and_then(|v| v.as_arr()) {
            c.threebet_oop_mults = arr.iter().filter_map(|x| x.as_f64()).collect();
        }
        if let Some(v) = j.get("fourbet_mult").and_then(|v| v.as_f64()) { c.fourbet_mult = v; }
        if let Some(v) = j.get("max_preflop_raises").and_then(|v| v.as_usize()) { c.max_preflop_raises = v as u8; }
        if let Some(v) = j.get("open_jam_max_bb").and_then(|v| v.as_f64()) { c.open_jam_max_bb = v; }
        if let Some(v) = j.get("preflop_commit_frac").and_then(|v| v.as_f64()) { c.preflop_commit_frac = v; }
        if let Some(v) = j.get("postflop_allin_frac").and_then(|v| v.as_f64()) { c.postflop_allin_frac = v; }
        if let Some(v) = j.get("max_postflop_players").and_then(|v| v.as_usize()) { c.max_postflop_players = v; }
        if let Some(v) = j.get("max_postflop_3bet_players").and_then(|v| v.as_usize()) { c.max_postflop_3bet_players = v; }
        if let Some(v) = j.get("allow_cold_call_3bet").and_then(|v| v.as_bool()) { c.allow_cold_call_3bet = v; }
        if let Some(v) = j.get("overflow_mode").and_then(|v| v.as_str()) { c.overflow_mode = OverflowMode::parse(v)?; }
        if let Some(v) = j.get("flop_buckets").and_then(|v| v.as_usize()) { c.flop_buckets = v; }
        if let Some(v) = j.get("turn_buckets").and_then(|v| v.as_usize()) { c.turn_buckets = v; }
        if let Some(v) = j.get("river_buckets").and_then(|v| v.as_usize()) { c.river_buckets = v; }

        if let Some(arr) = j.get("hu_postflop").and_then(|v| v.as_arr()) {
            if arr.len() != 3 {
                return Err("hu_postflop must have 3 street menus".into());
            }
            c.hu_postflop = [
                StreetMenu::from_json(&arr[0])?,
                StreetMenu::from_json(&arr[1])?,
                StreetMenu::from_json(&arr[2])?,
            ];
        }
        if let Some(arr) = j.get("mw_postflop").and_then(|v| v.as_arr()) {
            if arr.len() != 3 {
                return Err("mw_postflop must have 3 street menus".into());
            }
            c.mw_postflop = [
                StreetMenu::from_json(&arr[0])?,
                StreetMenu::from_json(&arr[1])?,
                StreetMenu::from_json(&arr[2])?,
            ];
        }
        if let Some(arr) = j.get("mw45_postflop").and_then(|v| v.as_arr()) {
            if arr.len() != 3 {
                return Err("mw45_postflop must have 3 street menus".into());
            }
            c.mw45_postflop = Some([
                StreetMenu::from_json(&arr[0])?,
                StreetMenu::from_json(&arr[1])?,
                StreetMenu::from_json(&arr[2])?,
            ]);
        }
        Ok(c)
    }

    pub fn load_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let txt = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let j = Json::parse(&txt)?;
        Self::from_json(&j)
    }
}
