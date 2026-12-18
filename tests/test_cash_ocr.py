"""Unit tests for cash-game OCR, dealer-button detection/matching and folded-seat spots:
    python tests/test_cash_ocr.py

Synthetic (no screenshots needed), so it runs anywhere including fresh clones.
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from preflop_hud.layout import DEFAULT_LAYOUT  # noqa: E402
from preflop_hud.reader import (  # noqa: E402
    Seat, TableState, annotate, find_dealer_buttons, parse_amount, read_table,
)
from preflop_hud.spot import derive_spot  # noqa: E402


def _box(cx, cy, w=80, h=20):
    return [[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
            [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]]


# ------------------------------------------------------------ 1. coin-icon amount parsing
assert parse_amount("19.7 BB") == (19.7, True)
assert parse_amount("0 199 BB") == (199.0, True)
assert parse_amount("075BB") == (75.0, True)
assert parse_amount("O4BB") == (4.0, True)
assert parse_amount("O 199 BB") == (199.0, True)
assert parse_amount("@49 BB") == (49.0, True)
assert parse_amount("©237.50 BB") == (237.5, True)
assert parse_amount("O 4.50") == (4.5, False)
assert parse_amount("@0.50") == (0.5, False)
assert parse_amount("OBB") == (0.0, True)
# Player names starting with letters/digits must NOT parse as amounts
for name in ("O123", "C4", "G99", "BigFishJessie", "WoodKoala3390", "JonnyBDope", "MRCIZZLE"):
    assert parse_amount(name) is None, (name, parse_amount(name))
print("coin-icon amount parsing OK")


# ------------------------------------------------------------ 2. synthetic cash 8-seat table
# Shorter cash felt (fh/fw = 0.419), white 'D' disk at hero seat 0 (u=0.408, v=0.856), plus a
# decoy white rectangular BB badge that used to outscore the real dealer button (4/pi = 1.27).
H, W = 1000, 1500
fx, fy, fw, fh = 187, 219, 1127, 472
img = np.full((H, W, 3), (35, 28, 25), np.uint8)
cv2.rectangle(img, (fx, fy), (fx + fw, fy + fh), (55, 110, 35), -1)  # green felt

# Decoy white rectangle (like a BB badge) with square-ish aspect ratio
bx0, by0 = int(fx + 0.01 * fw), int(fy + 0.52 * fh)
cv2.rectangle(img, (bx0, by0), (bx0 + 30, by0 + 28), (245, 245, 245), -1)

# Real white dealer button disk with dark 'D' inside at hero's cash BTN spot (u=0.408, v=0.856)
dx, dy = int(fx + 0.408 * fw), int(fy + 0.856 * fh)
cv2.circle(img, (dx, dy), 19, (245, 245, 245), -1)
cv2.putText(img, "D", (dx - 9, dy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 3)

btns = find_dealer_buttons(img, (fx, fy, fw, fh))
assert len(btns) == 1, btns
assert abs(btns[0][0] - dx) < 3 and abs(btns[0][1] - dy) < 3, btns
print("dealer button filter rejects white rectangle & finds D disk OK")

# Synthetic OCR boxes matching the cash 8-seat geometry (bottom seats lower, side seats inward)
cash_seats = [
    (0.541, 1.212, "ilovebradenc..", "049 BB"),
    (0.087, 1.007, "JonnyBDope", "075BB"),
    (-0.012, 0.478, "SeasonRobin9..", "250 BB"),
    (0.060, 0.053, "Sum Ting Won..", "O 199 BB"),
    (0.465, -0.076, "BigFishJessie", "237.50 BB"),
    (0.947, 0.059, "WoodKoala3390", "199 BB"),
    (1.020, 0.481, "Jerry Curls", "148.50 BB"),
    (0.920, 1.013, "MRCIZZLE", "201.50 BB"),
]
ocr_res = [
    (_box(fx + 1.05 * fw, fy - 0.39 * fh), "BLINDS", 0.99),
    (_box(fx + 1.05 * fw, fy - 0.34 * fh), "0.01/0.02", 0.99),
    (_box(fx + 0.50 * fw, fy + 0.29 * fh), "POT: O4 BB", 0.99),
    # Stray avatar artifact beside seat 7 (like '@o' on glasses) MUST NOT steal seat 7's name
    (_box(fx + 0.820 * fw, fy + 0.942 * fh, 24, 16), "@o", 0.70),
    # Stray coin icon read as standalone "0" next to seat 0 MUST NOT mark hero as acting
    (_box(fx + 0.500 * fw, fy + 1.212 * fh, 16, 16), "0", 0.80),
]
for u, v, name, stk in cash_seats:
    ocr_res.append((_box(fx + u * fw, fy + (v - 0.080) * fh), name, 0.99))
    ocr_res.append((_box(fx + u * fw, fy + v * fh), stk, 0.99))

st = read_table(img, ocr_result=ocr_res)
assert st.ok, st.error
assert st.pot == 4.0, st.pot
assert st.button_seat == 0 and st.button_source == "button", (st.button_seat, st.button_source)
assert [s.name for s in st.seats] == [c[2] for c in cash_seats], [s.name for s in st.seats]
assert [s.stack for s in st.seats] == [49.0, 75.0, 250.0, 199.0, 237.5, 199.0, 148.5, 201.5]
assert not st.seats[0].acting, "standalone '0' from coin icon must not mark seat acting"
# All folded seats lack FOLD labels, no SB/BB labels on screen -> spot must STILL find BTN via D
st.seats[3].has_cards = True
st.seats[7].has_cards = True
sp = derive_spot(st)
assert sp["hero_pos"] == "BTN" and sp["n_players"] == 8 and sp["blind_source"] == "dealer button", sp
assert not sp["warnings"], sp["warnings"]
assert sp["positions"] == {
    "3": "UTG", "4": "UTG1", "5": "LJ", "6": "HJ", "7": "CO", "0": "BTN", "1": "SB", "2": "BB"
}, sp["positions"]
# annotate() draws the magenta dealer button overlay without error
ann = annotate(img, st)
assert ann.shape == img.shape
print("synthetic cash 8-seat BTN + names + pot + folded-without-badge OK")


# ------------------------------------------------------------ 3. dead button & sitting-out cash seat
st_dead = TableState(ok=True, sb=0.01, bb=0.02, ante=0.0, pot=1.5, button_seat=6)
st_dead.seats = [Seat(i, present=True, stack=100.0, has_cards=(i in (0, 3, 7))) for i in range(8)]
st_dead.seats[6].labels = ["sitting_out"]   # cash player sitting out on the button (dead button)
sp_dead = derive_spot(st_dead)
assert sp_dead["n_players"] == 7 and sp_dead["hero_pos"] == "BB" and sp_dead["sb_seat"] == 7, sp_dead
assert sp_dead["blind_source"] == "dealer button" and not sp_dead["warnings"], sp_dead
print("dead button on sitting-out seat OK")


# ------------------------------------------------------------ 4. visual fold detection (no FOLD badges) + felt trim
img_f = img.copy()
# Narrow green avatar protrusion sticking 20px above the felt top rail: find_felt must trim it
cv2.rectangle(img_f, (fx + int(0.65 * fw), fy - 20), (fx + int(0.665 * fw), fy + 2), (55, 110, 35), -1)
# Draw dimmed hero cards (V ~ 85) in hero_cards zone -> hero folded without a FOLD label
cv2.rectangle(img_f, (fx + int(0.47 * fw), fy + int(0.80 * fh)),
              (fx + int(0.56 * fw), fy + int(1.03 * fh)), (85, 85, 85), -1)
# Draw bright avatars (V=225) for active seats 2, 3 (plus card backs on 2, 3) and dimmed avatars (V=90) for
# folded seats 0, 1, 4, 5, 6, 7 (no cards, no FOLD text). Also leave seat 5 bright with no cards on a separate
# check to ensure a 1-frame card-back flicker on a bright active avatar is NOT misread as a fold.
du0, dv0, du1, dv1 = DEFAULT_LAYOUT["card_back_box"]
for i, (u, v, _, _) in enumerate(cash_seats):
    side = 1 if (i != 0 and u < 0.5) else -1
    ax, ay = int(fx + (u + side * 0.095) * fw), int(fy + (v - 0.04) * fh)
    active = i in (2, 3)
    col = (225, 225, 225) if active else (90, 90, 90)
    cv2.circle(img_f, (ax, ay), int(0.03 * fw), col, -1)
    if active:
        cv2.rectangle(img_f, (int(fx + (u + du0) * fw), int(fy + (v + dv0) * fh)),
                      (int(fx + (u + du1) * fw), int(fy + (v + dv1) * fh)), (160, 160, 160), -1)

st_f = read_table(img_f, ocr_result=ocr_res)
assert st_f.felt == st.felt, f"green protrusion leaked into felt: {st_f.felt} vs {st.felt}"
assert [s.idx for s in st_f.seats if s.folded] == [0, 1, 4, 5, 6, 7], [(s.idx, s.labels) for s in st_f.seats]
assert [s.idx for s in st_f.seats if not s.folded] == [2, 3], [(s.idx, s.labels) for s in st_f.seats]

# Bright avatar with a 1-frame card-back flicker (seat 5 bright, no cards) must NOT be tagged folded
img_flicker = img_f.copy()
u5, v5 = cash_seats[5][0], cash_seats[5][1]
cv2.circle(img_flicker, (int(fx + (u5 - 0.095) * fw), int(fy + (v5 - 0.04) * fh)),
           int(0.03 * fw), (225, 225, 225), -1)
st_fl = read_table(img_flicker, ocr_result=ocr_res)
assert not st_fl.seats[5].folded and [s.idx for s in st_fl.seats if s.folded] == [0, 1, 4, 6, 7]

# Hero with bright white cards on felt (even if rank OCR missed for 1 frame and avatar is dark/timer-dimmed)
# MUST NOT be tagged folded!
img_hero_bright = img_f.copy()
cv2.rectangle(img_hero_bright, (fx + int(0.47 * fw), fy + int(0.80 * fh)),
              (fx + int(0.56 * fw), fy + int(1.03 * fh)), (245, 245, 245), -1)
st_hb = read_table(img_hero_bright, ocr_result=ocr_res)
assert not st_hb.seats[0].folded, f"hero with bright cards misread as folded: {st_hb.seats[0].labels}"

# Villain with dark avatar & missing card backs while showing CHECK label MUST NOT be tagged folded!
u5, v5 = cash_seats[5][0], cash_seats[5][1]
ocr_check = list(ocr_res) + [(_box(fx + u5 * fw, fy + (v5 + 0.08) * fh), "CHECK", 0.99)]
st_chk = read_table(img_f, ocr_result=ocr_check)
assert "check" in st_chk.seats[5].labels and not st_chk.seats[5].folded, st_chk.seats[5].labels

# Tracker marks hero folded (and in_hand=False) when hero's cards dim without a FOLD text badge
from preflop_hud.tracker import Tracker, observe  # noqa: E402
tr = Tracker()
st_start = TableState(ok=True, sb=0.01, bb=0.02, pot=1.5, button_seat=1,
                      hero_cards={"ranks": ["K", "6"], "suits": ["h", "s"], "suited": False, "complete": True})
st_start.seats = [Seat(i, present=True, stack=100.0, has_cards=True) for i in range(8)]
tr.update(observe(st_start, derive_spot(st_start), t=1.0))
assert tr.in_hand
tr.update(observe(st_f, derive_spot(st_f), t=2.0))
assert 0 in tr.hand.folded and not tr.in_hand, (tr.hand.folded, tr.in_hand)
print("visual fold detection (hero dimmed cards + dimmed avatars + bright-card guard + felt trim + tracker) OK")


# ------------------------------------------------------------ 5. octagonal warm olive-green special-theme table
# ClubWPT Gold treasure-hall theme: olive-green felt (H ~ 33..43, fh/fw ~ 0.497), wider side seats,
# hero FOLD badge at v=1.27 (must not be misclassified as bottom action button), sunlit background window
# behind right seat (warm cream R-B ~ +34 must not trigger card_back_fraction), and avatar timer at dx=0.117.
Ho, Wo = 691, 1024
ox, oy, ow, oh = 194, 153, 638, 317
img_oct = np.full((Ho, Wo, 3), (38, 34, 46), np.uint8)
# Olive-green felt with golden lighting gradient (H=42 top -> H=33 bottom, BGR ~(80, 156, 128) -> (81, 153, 141))
for row in range(oh):
    t = row / max(oh - 1, 1)
    bgr = (int(78 + 10 * t), int(156 - 4 * t), int(124 + 22 * t))
    img_oct[oy + row, ox:ox + ow] = bgr
# White 'D' button at seat 5 (top right, u=0.819, v=0.049)
dxo, dyo = int(ox + 0.819 * ow), int(oy + 0.049 * oh)
cv2.circle(img_oct, (dxo, dyo), 11, (245, 245, 245), -1)
cv2.putText(img_oct, "D", (dxo - 6, dyo + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 2)
# Cool slate-grey card backs above seat 2 (El Cindico) & seat 7 (Zwww)
for (su, sv) in [(-0.164, 0.500), (0.991, 1.011)]:
    du0, dv0, du1, dv1 = DEFAULT_LAYOUT["card_back_box"]
    cv2.rectangle(img_oct, (int(ox + (su + du0) * ow), int(oy + (sv + dv0) * oh)),
                  (int(ox + (su + du1) * ow), int(oy + (sv + dv1) * oh)), (98, 88, 80), -1)
# Warm cream sunlit window behind folded seat 6 (Flushmaker1): must NOT trigger has_cards!
du0, dv0, du1, dv1 = DEFAULT_LAYOUT["card_back_box"]
cv2.rectangle(img_oct, (int(ox + (1.178 + du0) * ow), int(oy + (0.500 + dv0) * oh)),
              (int(ox + (1.178 + du1) * ow), int(oy + (0.500 + dv1) * oh)), (141, 155, 179), -1)

oct_seats = [
    (0.556, 1.200, "DuperPoker", "38.1 BB"),
    (0.023, 1.011, "DTown1971", "7.9 BB"),
    (-0.164, 0.500, "El Cindico", "23.1 BB"),
    (-0.018, 0.069, "YodaGma", "20.3 BB"),
    (0.455, -0.081, "TexasMicro", "21.4 BB"),
    (1.031, 0.065, "Subset", "42.3 BB"),
    (1.178, 0.500, "Flushmaker1", "50.9 BB"),
    (0.991, 1.011, "Zwww", "16.6 BB"),
]
ocr_oct = [
    (_box(ox + 0.944 * ow, oy - 0.415 * oh), "BLINDS", 0.99),
    (_box(ox + 0.944 * ow, oy - 0.366 * oh), "1,250/2,500(300)", 0.99),
    (_box(ox + 0.499 * ow, oy + 0.287 * oh), "POT: 5.46 BB", 0.99),
    (_box(ox + 0.111 * ow, oy + 0.457 * oh), "3 BB", 0.99),
    (_box(ox + 0.947 * ow, oy + 0.457 * oh), "0.5 BB", 0.99),
    (_box(ox + 0.794 * ow, oy + 0.752 * oh), "1 BB", 0.99),
    (_box(ox + 0.549 * ow, oy + 1.271 * oh), "FOLD", 0.99),   # hero FOLD badge at v=1.271!
    (_box(ox - 0.159 * ow, oy + 0.574 * oh), "RAISE", 0.99),
    (_box(ox + 1.170 * ow, oy + 0.574 * oh), "FOLD", 0.99),
    (_box(ox + 0.874 * ow, oy + 0.972 * oh, 20, 20), "14", 0.99),  # Zwww timer
]
for u, v, name, stk in oct_seats:
    ocr_oct.append((_box(ox + u * ow, oy + (v - 0.075) * oh), name, 0.99))
    ocr_oct.append((_box(ox + u * ow, oy + v * oh), stk, 0.99))

st_oct = read_table(img_oct, ocr_result=ocr_oct)
assert st_oct.ok and len(st_oct.seats) == 8, (st_oct.ok, st_oct.error, len(st_oct.seats))
assert [s.stack for s in st_oct.seats] == [38.1, 7.9, 23.1, 20.3, 21.4, 42.3, 50.9, 16.6], [s.stack for s in st_oct.seats]
assert [s.bet for s in st_oct.seats] == [0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.5, 1.0], [s.bet for s in st_oct.seats]
assert st_oct.seats[0].folded and not st_oct.hero_buttons, (st_oct.seats[0].labels, st_oct.hero_buttons)
assert st_oct.seats[2].has_cards and st_oct.seats[7].has_cards and not st_oct.seats[6].has_cards
assert st_oct.seats[7].acting and st_oct.button_seat == 5
sp_oct = derive_spot(st_oct)
assert sp_oct["n_players"] == 8 and sp_oct["hero_pos"] == "UTG" and sp_oct["villain"]["pos"] == "LJ" and not sp_oct["warnings"]
print("octagonal olive-green special-theme table (felt + 8 seats + hero badge + window filter + timer) OK")
print("all tests passed")
