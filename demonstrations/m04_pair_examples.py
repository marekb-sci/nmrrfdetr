"""The same fixed set of close peaks for the M04 panels and offline viewer."""

# Keep the examples fixed. Selection illustrates different outcomes, not their frequencies.
# Each tuple gives the simulation, the background ID, and a short description of the pair.
SPLITS = [
    ("early", 10, "Early split"),
    ("late", 10, "Late split"),
    ("early", 178, "Early split"),
    ("late", 178, "Late split"),
]
MOTIONS = [
    ("random", 171, "One peak\nstays still"),
    ("random", 161, "Diverging\npaths"),
    ("random", 172, "Shared\nhorizontal drift"),
    ("random", 215, "Unequal\ndistances"),
]
GAPS = [
    ("early", 19, "Early split"),
    ("late", 19, "Late split"),
    ("middle", 19, "Late split\n1.5 LW gap"),
    ("wide", 19, "Late split\n3 LW gap"),
]
HARD = [
    ("timing", 10, "Different\nspeeds"),
    ("reverse", 13, "Opposite\ndirections"),
    ("reverse_wide", 13, "Opposite\n3 LW gap"),
    ("original", 10, "Long M01\nsplit"),
]
DISAGREE = [
    ("early", 225, "Early split"),
    ("late", 225, "Late split"),
    ("early", 230, "Early split"),
    ("late", 230, "Late split"),
]
POSTER = SPLITS[:2] + DISAGREE[:2] + GAPS + MOTIONS + HARD
# These four scenes were chosen after D finished. Keep the earlier set unchanged.
LARGE_ENCODER = [
    ("random", 43, "One peak\nturns back"),
    ("random", 178, "Shared\ninitial drift"),
    ("early", 231, "Early split"),
    ("late", 231, "Late split"),
]
ORIGINALS = [
    ("fixtures", 0, "Long late\nsplit"),
    ("fixtures", 1, "Long late\nsplit"),
    ("fixtures", 2, "Nearly\ncoincident"),
    ("fixtures", 3, "Nearly\ncoincident"),
]
PAGES = [
    (
        "Same endpoints, different timing",
        "Each pair of rows shares the same starts, endpoints, amplitudes, noise and neighbors. Only the timing changes.",
        SPLITS,
    ),
    (
        "Two motions from one starting point",
        "Both peaks start together. The dashed lines show how far each travels along the projected direction.",
        MOTIONS,
    ),
    (
        "How much does a head start help?",
        "On background 19 the last three rows keep the same motion and move the starting points apart. LW means linewidths.",
        GAPS,
    ),
    (
        "A shared segment can hide two paths",
        "The middle rows move the two opposing paths apart without changing their motion. The last row uses the longer M01 paths.",
        HARD,
    ),
    (
        "When the start moves across the grid",
        "The last three rows keep the same motion while the starting gap increases from zero to three linewidths.",
        [
            ("early", 10, "Early split"),
            ("late", 10, "Late split"),
            ("middle", 10, "Late split\n1.5 LW gap"),
            ("wide", 10, "Late split\n3 LW gap"),
        ],
    ),
    (
        "Crowded or just difficult to track?",
        "Each second row is a control with the same motion, amplitudes, noise and background peaks. Only the two positions move.",
        [
            ("early", 26, "Early split"),
            ("early_wide", 26, "Early split\n3 LW gap"),
            ("original", 12, "Long M01\nsplit"),
            ("original_wide", 12, "Long M01\n3 LW gap"),
        ],
    ),
    (
        "Two speeds on the same segment",
        "Two straight paths can pass the position gate. Check the bends at half time and compare with the single steady peak.",
        [
            ("timing", 5, "Two speeds"),
            ("one_line", 5, "One steady\npeak"),
            ("timing", 57, "Two speeds"),
            ("timing_wide", 57, "Two speeds\n3 LW gap"),
        ],
    ),
    (
        "What if there is only one peak?",
        "Each control replaces both moving peaks with one stationary peak at their start. Two colored curves then signal an extra start.",
        [
            ("late", 26, "Late split"),
            ("summed", 26, "One static\npeak"),
            ("late", 144, "Late split"),
            ("summed", 144, "One static\npeak"),
        ],
    ),
    (
        "Two difficult late splits",
        "The original M04B and M04C runs disagreed on 225 and 230. Each early split shows the same peaks separating sooner.",
        DISAGREE,
    ),
    (
        "Both trajectory centers in one 8 × 8 cell",
        "Both true box centers share an 8 px cell. Labels above the plots describe the source tokens of the displayed paths.",
        [
            ("early", 13, "Early split"),
            ("late", 13, "Late split"),
            ("early", 176, "Early split"),
            ("early", 236, "Early split"),
        ],
    ),
    (
        "The first four backgrounds, early split",
        "Consecutive scenes with no selection by outcome. The next page shows the same four backgrounds with a later split.",
        [("early", i, "Early split") for i in range(4)],
    ),
    (
        "The first four backgrounds, late split",
        "Compare each row with the same row on the previous page. A dashed curve without a colored trace means no selected prediction.",
        [("late", i, "Late split") for i in range(4)],
    ),
]
D_PAGE = (
    "When does the large encoder find both paths?",
    "D uses two slots of one token on 043. Only D gets both paths on 178. Background 231 is D’s only successful late split out of 256.",
    LARGE_ENCODER,
)


def comparison_pages(include_d):
    return PAGES + [D_PAGE] if include_d else PAGES
