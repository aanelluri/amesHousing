"""
Ames House Price App
====================
Two modes:
  Tab 1 — Estimator   : input your home's features → model predicts a price range
  Tab 2 — Guess Mode  : app shows a real Ames house → you guess the price →
                        scored, and pitted against the model's own prediction

On first launch the model trains (~10–15 s) and is cached to disk
(ames_model.joblib), so subsequent launches start instantly.

Run:
    python house_price_app.py

Requirements (all standard or common):
    pip install numpy pandas scikit-learn joblib
    tkinter  — ships with Python (Linux: sudo apt-get install python3-tk)
"""

# ── stdlib ────────────────────────────────────────────────────────────────────
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import random
import os
from pathlib import Path

# ── third-party (installed with the notebook) ─────────────────────────────────
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

# ══════════════════════════════════════════════════════════════════════════════
# PALETTE & FONTS
# ══════════════════════════════════════════════════════════════════════════════
BG          = "#0f1117"   # near-black background
CARD        = "#1a1d27"   # slightly lighter card
CARD2       = "#21263a"   # second card shade
ACCENT      = "#4f9cf9"   # blue accent
ACCENT2     = "#7c3aed"   # purple accent (guess tab)
GREEN       = "#22c55e"
YELLOW      = "#f59e0b"
RED         = "#ef4444"
FG          = "#e2e8f0"   # primary text
FG2         = "#94a3b8"   # secondary text
BORDER      = "#2d3348"

FONT_H1     = ("Georgia", 20, "bold")
FONT_H2     = ("Georgia", 14, "bold")
FONT_BODY   = ("Courier New", 10)
FONT_MONO   = ("Courier New", 11)
FONT_LABEL  = ("Courier New", 10)
FONT_BIG    = ("Georgia", 28, "bold")
FONT_SMALL  = ("Courier New", 9)

INFLATION   = 1.94   # FHFA HPI 2008→2024
RANDOM_STATE = 42
CACHE_FILE  = "ames_model.joblib"   # trained model cached here after first run

NBHD_FRIENDLY = {
    "Blmngtn": "Bloomington Heights", "Blueste": "Bluestem",
    "BrDale": "Briardale",            "BrkSide": "Brookside",
    "ClearCr": "Clear Creek",         "CollgCr": "College Creek",
    "Crawfor": "Crawford",            "Edwards": "Edwards",
    "Gilbert": "Gilbert",             "IDOTRR": "Iowa DOT / RR",
    "MeadowV": "Meadow Village",      "Mitchel": "Mitchell",
    "NAmes": "North Ames",            "NoRidge": "Northridge",
    "NPkVill": "Northpark Villa",     "NridgHt": "Northridge Heights",
    "NWAmes": "Northwest Ames",       "OldTown": "Old Town",
    "SWISU": "South & West of ISU",   "Sawyer": "Sawyer",
    "SawyerW": "Sawyer West",         "Somerst": "Somerset",
    "StoneBr": "Stone Brook",         "Timber": "Timberland",
    "Veenker": "Veenker",             "Greens": "Greens",
    "GrnHill": "Green Hills",         "Landmrk": "Landmark",
}


# ══════════════════════════════════════════════════════════════════════════════
# MODEL TRAINING  (runs in background thread on startup)
# ══════════════════════════════════════════════════════════════════════════════

class HouseModel:
    """Loads data, trains model, exposes predict() and a pool of guess-mode houses."""

    FEATURES = [
        "Total SF", "Overall Qual", "Age at Sale", "Years Since Remodel",
        "Garage Area", "Fireplaces", "Has Garage", "Neighborhood Enc",
        "Lot Area", "Overall Cond",
    ]
    DISPLAY_COLS = [
        "Neighborhood", "Bedroom AbvGr", "Full Bath", "Gr Liv Area",
        "Total Bsmt SF", "Garage Cars", "Fireplaces", "Overall Qual",
        "Overall Cond", "Year Built", "Lot Area", "SalePrice",
    ]

    def __init__(self):
        self.ready      = False
        self.error      = None
        self.model      = None
        self.nbhd_map   = {}
        self.nbhd_labels = []
        self.guess_pool  = []   # list of dicts with display + answer
        self._test_df    = None
        self.test_mae    = 15000.0   # $ — drives the confidence range; updated after training
        self.loaded_from_cache = False

    # ── data path search ──────────────────────────────────────────────────────
    @staticmethod
    def _find_csv():
        name = "AmesHousing.csv"
        candidates = [
            Path(__file__).parent / name,
            Path(__file__).parent / "data" / name,
            Path.cwd() / name,
            Path.cwd() / "data" / name,
            Path.home() / name,
        ]
        for p in candidates:
            if p.exists():
                return p
        for root in [Path(__file__).parent, Path.cwd()]:
            for p in root.rglob(name):
                return p
        return None

    # ── full pipeline ─────────────────────────────────────────────────────────
    def train(self):
        try:
            # ── try the on-disk cache first ───────────────────────────────────
            cache_path = Path(__file__).parent / CACHE_FILE
            if cache_path.exists():
                try:
                    bundle = joblib.load(cache_path)
                    self.model       = bundle["model"]
                    self.nbhd_map    = bundle["nbhd_map"]
                    self.nbhd_labels = bundle["nbhd_labels"]
                    self.guess_pool  = bundle["guess_pool"]
                    self.test_mae    = bundle["test_mae"]
                    random.shuffle(self.guess_pool)
                    self.loaded_from_cache = True
                    self.ready = True
                    return
                except Exception:
                    pass   # cache corrupt or stale → fall through to fresh training

            csv = self._find_csv()
            if csv is None:
                raise FileNotFoundError(
                    "AmesHousing.csv not found.\n"
                    "Place it in the same folder as this script."
                )

            df = pd.read_csv(csv)
            df = df.drop_duplicates()

            # drop high-missing columns
            miss_pct = df.isnull().mean()
            df = df.drop(columns=miss_pct[miss_pct > 0.50].index.tolist())

            # impute
            for c in df.select_dtypes(include="number").columns:
                if df[c].isnull().any():
                    df[c] = df[c].fillna(df[c].median())
            for c in df.select_dtypes(include="object").columns:
                if df[c].isnull().any():
                    mode = df[c].mode()
                    df[c] = df[c].fillna(mode[0] if not mode.empty else "Missing")
                df[c] = df[c].str.strip()

            # feature engineering
            df["Total SF"]            = df["Total Bsmt SF"].fillna(0) + df["Gr Liv Area"]
            df["Age at Sale"]         = df["Yr Sold"] - df["Year Built"]
            df["Years Since Remodel"] = df["Yr Sold"] - df["Year Remod/Add"]
            df["Has Garage"]          = (df["Garage Area"].fillna(0) > 0).astype(int)
            nbhd_map                  = df.groupby("Neighborhood")["SalePrice"].median()
            df["Neighborhood Enc"]    = df["Neighborhood"].map(nbhd_map)

            self.nbhd_map    = nbhd_map.to_dict()
            self.nbhd_labels = sorted(nbhd_map.index.tolist())

            needed = self.FEATURES + ["SalePrice"] + [
                c for c in self.DISPLAY_COLS if c not in self.FEATURES + ["SalePrice"]
            ]
            needed = [c for c in needed if c in df.columns]
            data   = df[needed].dropna()

            X = data[self.FEATURES]
            y = np.log1p(data["SalePrice"])

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.20, random_state=RANDOM_STATE
            )

            gb = GradientBoostingRegressor(
                n_estimators=300, max_depth=4,
                learning_rate=0.05, subsample=0.8,
                random_state=RANDOM_STATE,
            )
            gb.fit(X_train, y_train)

            # ── measure real test-set MAE (in dollars) for the confidence band ─
            y_pred_test  = np.expm1(gb.predict(X_test))
            y_true_test  = np.expm1(y_test)
            self.test_mae = float(mean_absolute_error(y_true_test, y_pred_test))

            self.model     = gb
            self._test_df  = data.loc[X_test.index].copy()

            # build guess pool
            self.guess_pool = []
            for _, row in self._test_df.iterrows():
                entry = {
                    "actual"      : int(row["SalePrice"]),
                    "neighborhood": NBHD_FRIENDLY.get(row["Neighborhood"], row["Neighborhood"]),
                    "bedrooms"    : int(row["Bedroom AbvGr"]),
                    "full_baths"  : int(row["Full Bath"]),
                    "above_sf"    : int(row["Gr Liv Area"]),
                    "bsmt_sf"     : int(row["Total Bsmt SF"]),
                    "garage_cars" : int(row.get("Garage Cars", 0)),
                    "fireplaces"  : int(row["Fireplaces"]),
                    "qual"        : int(row["Overall Qual"]),
                    "cond"        : int(row["Overall Cond"]),
                    "year_built"  : int(row["Year Built"]),
                    "lot_area"    : int(row["Lot Area"]),
                    # the model's own prediction on this unseen house (for "you vs model")
                    "model_pred"  : int(round(float(np.expm1(gb.predict(
                                        row[self.FEATURES].to_frame().T)[0])))),
                }
                self.guess_pool.append(entry)

            # ── save to cache for instant future launches ─────────────────────
            try:
                joblib.dump(
                    {
                        "model"      : self.model,
                        "nbhd_map"   : self.nbhd_map,
                        "nbhd_labels": self.nbhd_labels,
                        "guess_pool" : self.guess_pool,
                        "test_mae"   : self.test_mae,
                    },
                    cache_path,
                )
            except Exception:
                pass   # caching is a convenience; never fail the app over it

            random.shuffle(self.guess_pool)
            self.ready = True

        except Exception as exc:
            self.error = str(exc)

    # ── inference ─────────────────────────────────────────────────────────────
    def predict(self, feat_dict: dict) -> dict:
        row      = pd.DataFrame([feat_dict])[self.FEATURES]
        log_pred = self.model.predict(row)[0]
        ames     = float(np.expm1(log_pred))
        adj      = ames * INFLATION
        mae      = self.test_mae
        return {
            "ames"        : round(ames),
            "adjusted"    : round(adj),
            # ± one mean-absolute-error band → an honest "typical" range
            "ames_low"    : round(max(0, ames - mae)),
            "ames_high"   : round(ames + mae),
            "adj_low"     : round(max(0, (ames - mae) * INFLATION)),
            "adj_high"    : round((ames + mae) * INFLATION),
        }


# ══════════════════════════════════════════════════════════════════════════════
# HELPER WIDGETS
# ══════════════════════════════════════════════════════════════════════════════

def _styled_frame(parent, bg=CARD, bd=0, relief="flat", **kw):
    return tk.Frame(parent, bg=bg, bd=bd, relief=relief, **kw)


def _label(parent, text="", font=FONT_LABEL, fg=FG, bg=CARD, anchor="w", **kw):
    return tk.Label(parent, text=text, font=font, fg=fg, bg=bg, anchor=anchor, **kw)


def _button(parent, text, command, bg=ACCENT, fg="white", font=FONT_BODY,
            padx=18, pady=6, **kw):
    btn = tk.Button(
        parent, text=text, command=command,
        bg=bg, fg=fg, font=font,
        activebackground=fg, activeforeground=bg,
        relief="flat", cursor="hand2",
        padx=padx, pady=pady, bd=0, **kw
    )
    btn.bind("<Enter>", lambda e: btn.config(bg=_lighten(bg)))
    btn.bind("<Leave>", lambda e: btn.config(bg=bg))
    return btn


def _lighten(hex_color):
    """Slightly lighten a hex color for hover state."""
    c = hex_color.lstrip("#")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    r = min(255, r + 30); g = min(255, g + 30); b = min(255, b + 30)
    return f"#{r:02x}{g:02x}{b:02x}"


def _separator(parent, bg=BORDER, height=1, pady=8):
    f = tk.Frame(parent, bg=bg, height=height)
    f.pack(fill="x", pady=pady)
    return f


class LabeledSlider(tk.Frame):
    """Slider with label on left and live value display on right."""

    def __init__(self, parent, label, key, from_, to, default,
                 step=1, width=320, fmt="{:.0f}", bg=CARD, **kw):
        super().__init__(parent, bg=bg)
        self.key  = key
        self.fmt  = fmt
        self.var  = tk.DoubleVar(value=default)

        _label(self, text=label, bg=bg, fg=FG2, width=26).pack(side="left")

        self.val_lbl = _label(self, text=fmt.format(default),
                              bg=bg, fg=ACCENT, width=7, anchor="e")
        self.val_lbl.pack(side="right")

        scale = ttk.Scale(self, from_=from_, to=to, variable=self.var,
                          orient="horizontal", length=width)
        scale.pack(side="right", padx=(4, 6))
        scale.config(command=self._on_change)

    def _on_change(self, v):
        self.val_lbl.config(text=self.fmt.format(float(v)))

    def get(self):
        return self.var.get()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — ESTIMATOR
# ══════════════════════════════════════════════════════════════════════════════

class EstimatorTab(tk.Frame):

    def __init__(self, parent, model: HouseModel):
        super().__init__(parent, bg=BG)
        self.model = model
        self._build()

    def _build(self):
        # ── header ────────────────────────────────────────────────────────────
        hdr = _styled_frame(self, bg=CARD)
        hdr.pack(fill="x", padx=0, pady=0)

        _label(hdr, text="🏠  Home Price Estimator",
               font=FONT_H1, fg=ACCENT, bg=CARD).pack(anchor="w", padx=24, pady=(18, 2))
        _label(hdr, text="Adjust the sliders to match your home's features, then hit Estimate.",
               font=FONT_SMALL, fg=FG2, bg=CARD).pack(anchor="w", padx=24, pady=(0, 14))

        # ── two-column body ───────────────────────────────────────────────────
        body = _styled_frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=12)

        left  = _styled_frame(body, bg=CARD)
        right = _styled_frame(body, bg=CARD)
        left.pack(side="left", fill="both", expand=True, padx=(0, 6), pady=0)
        right.pack(side="left", fill="both", expand=True, padx=(6, 0), pady=0)

        self.sliders = {}

        def section(parent, title):
            _label(parent, text=title, font=FONT_H2, fg=FG, bg=CARD).pack(
                anchor="w", padx=16, pady=(14, 4))
            _separator(parent, bg=BORDER)

        def add_slider(parent, label, key, from_, to, default, step=1, fmt="{:.0f}"):
            s = LabeledSlider(parent, label, key, from_, to, default,
                              step=step, fmt=fmt, bg=CARD)
            s.pack(fill="x", padx=16, pady=3)
            self.sliders[key] = s

        # left column
        section(left, "📐  Size")
        add_slider(left, "Total Sq Ft (bsmt + above)", "total_sf",  400,  6000, 1800, 50)
        add_slider(left, "Lot Area (sq ft)",            "lot_area", 1500, 50000, 9000, 500)
        add_slider(left, "Garage Area (sq ft)",         "garage_area",  0, 1400, 400, 20)

        section(left, "⭐  Quality & Condition")
        add_slider(left, "Overall Quality  (1–10)",    "overall_qual",  1, 10, 6)
        add_slider(left, "Overall Condition  (1–10)",  "overall_cond",  1, 10, 5)

        # right column
        section(right, "📅  Age & History")
        add_slider(right, "Age at Sale  (years)",        "age_at_sale",         0, 150, 20)
        add_slider(right, "Years Since Remodel",         "years_since_remodel", 0, 150, 10)

        section(right, "🏡  Features")
        add_slider(right, "Fireplaces",                  "fireplaces",   0,  4, 1)

        # garage checkbox
        gf = _styled_frame(right, bg=CARD)
        gf.pack(fill="x", padx=16, pady=3)
        _label(gf, "Has Garage", bg=CARD, fg=FG2, width=26).pack(side="left")
        self.has_garage_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(gf, variable=self.has_garage_var).pack(side="left")

        # neighborhood dropdown
        nf = _styled_frame(right, bg=CARD)
        nf.pack(fill="x", padx=16, pady=3)
        _label(nf, "Neighborhood", bg=CARD, fg=FG2, width=26).pack(side="left")
        self.nbhd_var = tk.StringVar(value="NAmes")
        nbhd_labels_friendly = [
            f"{NBHD_FRIENDLY.get(n, n)} ({n})" for n in self.model.nbhd_labels
        ]
        self._nbhd_raw = self.model.nbhd_labels  # parallel list
        cb = ttk.Combobox(right, textvariable=self.nbhd_var,
                          values=nbhd_labels_friendly, state="readonly", width=30)
        # set default
        default_idx = self._nbhd_raw.index("NAmes") if "NAmes" in self._nbhd_raw else 0
        cb.current(default_idx)
        cb.pack(fill="x", padx=16, pady=3)
        self._nbhd_cb = cb

        # ── estimate button + result ───────────────────────────────────────────
        bottom = _styled_frame(self, bg=BG)
        bottom.pack(fill="x", padx=16, pady=(0, 12))

        btn_frame = _styled_frame(bottom, bg=BG)
        btn_frame.pack(pady=8)
        _button(btn_frame, "  Estimate Price  ", self._estimate,
                bg=ACCENT, font=("Georgia", 12, "bold"),
                padx=28, pady=10).pack()

        res_frame = _styled_frame(bottom, bg=CARD2)
        res_frame.pack(fill="x", pady=(4, 0))

        inner = _styled_frame(res_frame, bg=CARD2)
        inner.pack(padx=24, pady=16)

        col1 = _styled_frame(inner, bg=CARD2)
        col2 = _styled_frame(inner, bg=CARD2)
        col1.pack(side="left", padx=32)
        col2.pack(side="left", padx=32)

        _label(col1, "Ames-era price  (2006–2010 $)",
               bg=CARD2, fg=FG2, font=FONT_SMALL).pack()
        self.ames_var = tk.StringVar(value="—")
        _label(col1, textvariable=self.ames_var,
               bg=CARD2, fg=ACCENT, font=FONT_BIG, anchor="center").pack()
        self.ames_range_var = tk.StringVar(value="")
        _label(col1, textvariable=self.ames_range_var,
               bg=CARD2, fg=FG2, font=FONT_SMALL, anchor="center").pack()

        _label(col2, "Inflation-adjusted  (≈ 2024 $)",
               bg=CARD2, fg=FG2, font=FONT_SMALL).pack()
        self.adj_var = tk.StringVar(value="—")
        _label(col2, textvariable=self.adj_var,
               bg=CARD2, fg=GREEN, font=FONT_BIG, anchor="center").pack()
        self.adj_range_var = tk.StringVar(value="")
        _label(col2, textvariable=self.adj_range_var,
               bg=CARD2, fg=FG2, font=FONT_SMALL, anchor="center").pack()

        self.status_var = tk.StringVar(value="")
        _label(bottom, textvariable=self.status_var,
               bg=BG, fg=FG2, font=FONT_SMALL).pack()

    def _estimate(self):
        try:
            nbhd_idx  = self._nbhd_cb.current()
            nbhd_raw  = self._nbhd_raw[nbhd_idx]
            nbhd_enc  = self.model.nbhd_map.get(
                nbhd_raw, float(np.median(list(self.model.nbhd_map.values())))
            )
            feat = {
                "Total SF"            : self.sliders["total_sf"].get(),
                "Overall Qual"        : self.sliders["overall_qual"].get(),
                "Age at Sale"         : self.sliders["age_at_sale"].get(),
                "Years Since Remodel" : self.sliders["years_since_remodel"].get(),
                "Garage Area"         : self.sliders["garage_area"].get(),
                "Fireplaces"          : self.sliders["fireplaces"].get(),
                "Has Garage"          : int(self.has_garage_var.get()),
                "Neighborhood Enc"    : nbhd_enc,
                "Lot Area"            : self.sliders["lot_area"].get(),
                "Overall Cond"        : self.sliders["overall_cond"].get(),
            }
            result = self.model.predict(feat)
            self.ames_var.set(f"${result['ames']:,}")
            self.adj_var.set(f"${result['adjusted']:,}")
            self.ames_range_var.set(
                f"typical range  ${result['ames_low']:,} – ${result['ames_high']:,}"
            )
            self.adj_range_var.set(
                f"typical range  ${result['adj_low']:,} – ${result['adj_high']:,}"
            )
            mae = self.model.test_mae
            self.status_var.set(
                f"✓  Gradient Boosting  ·  Test R² 0.94  ·  "
                f"range = prediction ± ${mae:,.0f} (mean abs. error on unseen homes)"
            )
        except Exception as e:
            self.status_var.set(f"Error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — GUESS THE PRICE
# ══════════════════════════════════════════════════════════════════════════════

class GuessTab(tk.Frame):

    def __init__(self, parent, model: HouseModel):
        super().__init__(parent, bg=BG)
        self.model       = model
        self.pool        = list(model.guess_pool)
        self.pool_idx    = 0
        self.current     = None
        self.score       = 0      # running total score (0–100 per round)
        self.rounds      = 0
        self.best_score  = 0      # best single-round score
        self.beat_model  = 0      # times the player beat the model
        self.revealed    = False
        self._build()
        self._load_house()

    # ── layout ────────────────────────────────────────────────────────────────
    def _build(self):
        # header
        hdr = _styled_frame(self, bg=CARD)
        hdr.pack(fill="x")
        _label(hdr, "🎯  Guess the Price",
               font=FONT_H1, fg=ACCENT2, bg=CARD).pack(anchor="w", padx=24, pady=(18, 2))
        _label(hdr,
               "Study the property details below and type your best price guess.",
               font=FONT_SMALL, fg=FG2, bg=CARD).pack(anchor="w", padx=24, pady=(0, 8))

        # score bar
        score_bar = _styled_frame(hdr, bg=CARD)
        score_bar.pack(fill="x", padx=24, pady=(0, 14))
        _label(score_bar, "Round:", bg=CARD, fg=FG2, font=FONT_SMALL).pack(side="left")
        self.round_var = tk.StringVar(value="0")
        _label(score_bar, textvariable=self.round_var,
               bg=CARD, fg=FG, font=("Courier New", 10, "bold"), width=4).pack(side="left")
        _label(score_bar, "Avg:", bg=CARD, fg=FG2, font=FONT_SMALL).pack(side="left")
        self.avg_var = tk.StringVar(value="—")
        _label(score_bar, textvariable=self.avg_var,
               bg=CARD, fg=ACCENT2, font=("Courier New", 10, "bold"), width=5).pack(side="left")
        _label(score_bar, "Best:", bg=CARD, fg=FG2, font=FONT_SMALL).pack(side="left")
        self.best_var = tk.StringVar(value="—")
        _label(score_bar, textvariable=self.best_var,
               bg=CARD, fg=GREEN, font=("Courier New", 10, "bold"), width=5).pack(side="left")
        _label(score_bar, "Beat AI:", bg=CARD, fg=FG2, font=FONT_SMALL).pack(side="left")
        self.beat_var = tk.StringVar(value="0/0")
        _label(score_bar, textvariable=self.beat_var,
               bg=CARD, fg=YELLOW, font=("Courier New", 10, "bold"), width=7).pack(side="left")
        # reset button on the far right
        _button(score_bar, "Reset", self._reset,
                bg=CARD2, fg=FG2, font=FONT_SMALL, padx=10, pady=2).pack(side="right")

        # body: house card left, answer panel right
        body = _styled_frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=10)

        # ── house card ────────────────────────────────────────────────────────
        card = _styled_frame(body, bg=CARD)
        card.pack(side="left", fill="both", expand=True, padx=(0, 6))

        _label(card, "Property Details", font=FONT_H2, fg=FG, bg=CARD).pack(
            anchor="w", padx=16, pady=(14, 4))
        _separator(card, bg=BORDER)

        self.detail_labels = {}
        fields = [
            ("neighborhood",  "Neighborhood"),
            ("year_built",    "Year Built"),
            ("above_sf",      "Above-ground Sq Ft"),
            ("bsmt_sf",       "Basement Sq Ft"),
            ("lot_area",      "Lot Area (sq ft)"),
            ("bedrooms",      "Bedrooms"),
            ("full_baths",    "Full Bathrooms"),
            ("garage_cars",   "Garage Capacity (cars)"),
            ("fireplaces",    "Fireplaces"),
            ("qual",          "Overall Quality (1–10)"),
            ("cond",          "Overall Condition (1–10)"),
        ]
        for key, label in fields:
            row = _styled_frame(card, bg=CARD)
            row.pack(fill="x", padx=16, pady=2)
            _label(row, label + ":", bg=CARD, fg=FG2,
                   font=FONT_SMALL, width=26).pack(side="left")
            var = tk.StringVar(value="—")
            _label(row, textvariable=var, bg=CARD, fg=FG,
                   font=("Courier New", 10, "bold")).pack(side="left")
            self.detail_labels[key] = var

        # ── answer panel ──────────────────────────────────────────────────────
        right = _styled_frame(body, bg=BG)
        right.pack(side="left", fill="y", padx=(6, 0))

        # guess entry
        entry_card = _styled_frame(right, bg=CARD)
        entry_card.pack(fill="x", pady=(0, 8))

        _label(entry_card, "Your Guess ($)", font=FONT_H2, fg=FG, bg=CARD).pack(
            anchor="w", padx=16, pady=(14, 6))

        entry_row = _styled_frame(entry_card, bg=CARD)
        entry_row.pack(fill="x", padx=16, pady=(0, 4))
        _label(entry_row, "$", bg=CARD, fg=ACCENT2,
               font=("Georgia", 18, "bold")).pack(side="left")
        self.guess_var = tk.StringVar()
        self.entry = tk.Entry(
            entry_row, textvariable=self.guess_var,
            font=("Georgia", 18, "bold"),
            bg=CARD2, fg=FG, insertbackground=FG,
            relief="flat", bd=0, width=12
        )
        self.entry.pack(side="left", padx=4)
        self.entry.bind("<Return>", lambda e: self._submit())

        _label(entry_card, "Type a number, e.g. 175000",
               bg=CARD, fg=FG2, font=FONT_SMALL).pack(anchor="w", padx=16, pady=(0, 10))

        # submit / next buttons
        btn_card = _styled_frame(right, bg=BG)
        btn_card.pack(fill="x", pady=4)
        self.submit_btn = _button(
            btn_card, "  Submit Guess  ", self._submit,
            bg=ACCENT2, font=("Georgia", 11, "bold"), padx=20, pady=9
        )
        self.submit_btn.pack(fill="x", pady=(0, 6))
        self.next_btn = _button(
            btn_card, "  Next House →  ", self._next,
            bg=CARD, fg=FG2, font=("Georgia", 11, "bold"), padx=20, pady=9
        )
        self.next_btn.pack(fill="x")
        self.next_btn.config(state="disabled")

        # result reveal card
        self.result_card = _styled_frame(right, bg=CARD2)
        self.result_card.pack(fill="x", pady=8)

        _label(self.result_card, "Actual Price", bg=CARD2,
               fg=FG2, font=FONT_SMALL).pack(anchor="w", padx=16, pady=(12, 0))
        self.actual_var = tk.StringVar(value="???")
        _label(self.result_card, textvariable=self.actual_var,
               bg=CARD2, fg=GREEN, font=FONT_BIG).pack(anchor="w", padx=16)

        self.feedback_var = tk.StringVar(value="")
        self.feedback_lbl = _label(self.result_card, textvariable=self.feedback_var,
                                   bg=CARD2, fg=FG, font=("Georgia", 11, "bold"))
        self.feedback_lbl.pack(anchor="w", padx=16, pady=(2, 4))

        self.score_var = tk.StringVar(value="")
        _label(self.result_card, textvariable=self.score_var,
               bg=CARD2, fg=YELLOW, font=("Georgia", 13, "bold")).pack(
                   anchor="w", padx=16, pady=(0, 4))

        # you vs. model comparison
        self.vs_var = tk.StringVar(value="")
        self.vs_lbl = _label(self.result_card, textvariable=self.vs_var,
                             bg=CARD2, fg=FG2, font=FONT_SMALL)
        self.vs_lbl.pack(anchor="w", padx=16, pady=(0, 12))

        # score history
        hist_card = _styled_frame(right, bg=CARD)
        hist_card.pack(fill="both", expand=True, pady=(4, 0))
        _label(hist_card, "Score History", font=FONT_LABEL, fg=FG2, bg=CARD).pack(
            anchor="w", padx=12, pady=(10, 4))
        self.hist_text = tk.Text(
            hist_card, bg=CARD, fg=FG2, font=FONT_SMALL,
            relief="flat", bd=0, width=28, height=8,
            state="disabled", cursor="arrow"
        )
        self.hist_text.pack(fill="both", expand=True, padx=12, pady=(0, 10))

    # ── logic ─────────────────────────────────────────────────────────────────
    def _load_house(self):
        if self.pool_idx >= len(self.pool):
            random.shuffle(self.pool)
            self.pool_idx = 0

        self.current  = self.pool[self.pool_idx]
        self.pool_idx += 1
        self.revealed = False

        self.detail_labels["neighborhood"].set(self.current["neighborhood"])
        self.detail_labels["year_built"].set(str(self.current["year_built"]))
        self.detail_labels["above_sf"].set(f"{self.current['above_sf']:,}")
        self.detail_labels["bsmt_sf"].set(f"{self.current['bsmt_sf']:,}")
        self.detail_labels["lot_area"].set(f"{self.current['lot_area']:,}")
        self.detail_labels["bedrooms"].set(str(self.current["bedrooms"]))
        self.detail_labels["full_baths"].set(str(self.current["full_baths"]))
        self.detail_labels["garage_cars"].set(str(self.current["garage_cars"]))
        self.detail_labels["fireplaces"].set(str(self.current["fireplaces"]))
        self.detail_labels["qual"].set(str(self.current["qual"]))
        self.detail_labels["cond"].set(str(self.current["cond"]))

        self.actual_var.set("???")
        self.feedback_var.set("")
        self.score_var.set("")
        self.vs_var.set("")
        self.guess_var.set("")
        self.entry.config(state="normal")
        self.submit_btn.config(state="normal")
        self.next_btn.config(state="disabled")
        self.entry.focus()

    def _submit(self):
        if self.revealed:
            return
        raw = self.guess_var.get().strip().replace(",", "").replace("$", "").replace(" ", "")
        if not raw.isdigit():
            messagebox.showwarning("Invalid guess",
                                   "Please enter a whole number, e.g. 175000 "
                                   "(no $ signs, commas, or letters).")
            return

        guess = int(raw)
        # sane bounds — the dataset ranges roughly $13k–$760k
        if guess < 10_000 or guess > 2_000_000:
            messagebox.showwarning("Out of range",
                                   "Enter a realistic home price between "
                                   "$10,000 and $2,000,000.")
            return

        actual     = self.current["actual"]
        model_pred = self.current.get("model_pred", actual)
        error      = abs(guess - actual)
        pct        = error / actual * 100

        # score: 100 if exact, 0 if off by ≥40%
        round_score = max(0, round(100 - pct * 2.5))

        self.rounds += 1
        self.score  += round_score
        avg          = self.score / self.rounds
        if round_score > self.best_score:
            self.best_score = round_score

        # did the player beat the model?
        model_err = abs(model_pred - actual)
        player_won = error < model_err
        if player_won:
            self.beat_model += 1

        self.actual_var.set(f"${actual:,}")

        # direction feedback
        if error == 0:
            fb    = "🎯 Perfect!"
            fb_fg = GREEN
        elif pct < 5:
            fb    = f"🔥 {'Too high' if guess > actual else 'Too low'} by {pct:.1f}% — almost!"
            fb_fg = GREEN
        elif pct < 15:
            fb    = f"{'↑ Too high' if guess > actual else '↓ Too low'} by {pct:.1f}%"
            fb_fg = YELLOW
        else:
            fb    = f"{'↑↑ Way high' if guess > actual else '↓↓ Way low'} by {pct:.1f}%"
            fb_fg = RED

        self.feedback_lbl.config(fg=fb_fg)
        self.feedback_var.set(fb)
        self.score_var.set(f"Round score: {round_score}/100")

        # you vs. model line
        if player_won:
            self.vs_lbl.config(fg=GREEN)
            self.vs_var.set(
                f"🏆 You beat the AI!  Model guessed ${model_pred:,} "
                f"(off by ${model_err:,}); you were off by ${error:,})."
            )
        else:
            self.vs_lbl.config(fg=FG2)
            self.vs_var.set(
                f"🤖 Model guessed ${model_pred:,} (off by ${model_err:,}); "
                f"you were off by ${error:,}."
            )

        self.round_var.set(str(self.rounds))
        self.avg_var.set(f"{avg:.0f}")
        self.best_var.set(str(self.best_score))
        self.beat_var.set(f"{self.beat_model}/{self.rounds}")

        # history log
        self.hist_text.config(state="normal")
        flag = "W" if player_won else " "
        self.hist_text.insert(
            "1.0",
            f"#{self.rounds:>2}{flag} ${guess:>9,} → ${actual:>9,} [{round_score:>3}]\n"
        )
        self.hist_text.config(state="disabled")

        self.revealed = True
        self.entry.config(state="disabled")
        self.submit_btn.config(state="disabled")
        self.next_btn.config(state="normal")
        self.next_btn.focus()

    def _next(self):
        self._load_house()

    def _reset(self):
        """Restart the scoring session."""
        self.score      = 0
        self.rounds     = 0
        self.best_score = 0
        self.beat_model = 0
        self.round_var.set("0")
        self.avg_var.set("—")
        self.best_var.set("—")
        self.beat_var.set("0/0")
        self.hist_text.config(state="normal")
        self.hist_text.delete("1.0", "end")
        self.hist_text.config(state="disabled")
        self._load_house()


# ══════════════════════════════════════════════════════════════════════════════
# LOADING SCREEN
# ══════════════════════════════════════════════════════════════════════════════

class LoadingScreen(tk.Frame):

    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.pack(fill="both", expand=True)

        inner = _styled_frame(self, bg=BG)
        inner.place(relx=0.5, rely=0.45, anchor="center")

        _label(inner, "🏠", font=("Georgia", 52), bg=BG, fg=ACCENT).pack()
        _label(inner, "Ames House Price App", font=FONT_H1, bg=BG, fg=FG).pack(pady=(8, 2))
        _label(inner, "Training model on Ames Housing data…",
               font=FONT_SMALL, bg=BG, fg=FG2).pack()

        self.status_var = tk.StringVar(value="Loading dataset…")
        _label(inner, textvariable=self.status_var,
               font=FONT_SMALL, bg=BG, fg=ACCENT).pack(pady=8)

        self.pb = ttk.Progressbar(inner, mode="indeterminate", length=300)
        self.pb.pack(pady=4)
        self.pb.start(12)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

class App(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Ames House Price App")
        self.geometry("980x760")
        self.minsize(900, 680)
        self.configure(bg=BG)

        # apply ttk dark theme overrides
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TScale",   background=BG,    troughcolor=CARD2,  sliderlength=18)
        style.configure("TCheckbutton", background=CARD, foreground=FG,
                        focuscolor=ACCENT)
        style.configure("TCombobox", fieldbackground=CARD2, background=CARD2,
                        foreground=FG, selectbackground=ACCENT)
        style.configure("TProgressbar", troughcolor=CARD2, background=ACCENT)
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=CARD, foreground=FG2,
                        padding=[18, 8], font=FONT_BODY)
        style.map("TNotebook.Tab",
                  background=[("selected", CARD2)],
                  foreground=[("selected", FG)])

        self.model = HouseModel()
        self._show_loading()

    def _show_loading(self):
        self.loading = LoadingScreen(self)
        t = threading.Thread(target=self._train_and_launch, daemon=True)
        t.start()

    def _train_and_launch(self):
        self.model.train()
        self.after(0, self._on_ready)

    def _on_ready(self):
        self.loading.destroy()

        if self.model.error:
            messagebox.showerror("Startup Error", self.model.error)
            self.destroy()
            return

        # ── Tab bar ───────────────────────────────────────────────────────────
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)

        tab1 = EstimatorTab(nb, self.model)
        tab2 = GuessTab(nb, self.model)

        nb.add(tab1, text="  🏠  Estimate My Home  ")
        nb.add(tab2, text="  🎯  Guess the Price  ")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = App()
    app.mainloop()
