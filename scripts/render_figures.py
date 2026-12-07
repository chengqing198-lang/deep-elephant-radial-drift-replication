"""Render the three frozen publication figures with one physical print style."""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "figures"
SOURCE = REPO / "data"
MODEL = "M4_sparse_history336h"
STANDARD = "CLOSED_LOOP_STANDARD"
ARMS = dict(A0="A0_EVENT_GRAPH__WX0", M0="M0_deepSSF__WX0", citoMove="citoMove_MLP__WX1",
            iSSF="iSSF_GLM__WX1", TrajDiff="TrajDiff_24h__WX1")
NAMES = ("Fig1_Ruaha_Radial_Drift_and_Residual_Health", "Fig2_Gorongosa_Corridors_and_HII_Exposure",
         "Fig3_CrossSpecies_PriorSwap_and_Cyclone_Idai")
TITLES = (("Radial drift in Ruaha","Angular residual health"),
          ("Closed-loop forecast error","High-HII exposure"),
          ("Target-species radial swap","Cyclone Idai contrast"))
FONT = "Times New Roman"
WIDTH_MM = 159.2
HEIGHT_MM = 96.0
TICK_PT = 8.5
LABEL_PT = 10.0
TAG_PT = 11.5
SPINE = "#2B3236"
SPINE_LW = .75
GRID_LW = .45
DATA_LW = 1.15
TEAL = "#1B6B63"
RUST = "#AE5034"
STYLE = {
    "font.family": FONT, "font.size": TICK_PT, "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
    "axes.linewidth": SPINE_LW, "axes.edgecolor": SPINE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT, "axes.labelsize": LABEL_PT,
    "xtick.major.size": 3, "xtick.major.width": SPINE_LW, "xtick.direction": "out",
    "savefig.bbox": None, "text.color": SPINE, "axes.labelcolor": SPINE,
    "xtick.color": SPINE, "ytick.color": SPINE,
}


def one(rows, **keys):
    result, = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    return result


def require(condition, message):
    if not condition:
        raise ValueError(message)


def text_at(ax,x,y,s,**kw):
    ax.text(x,y,s,transform=ax.transAxes,va="center",fontsize=TICK_PT,**kw)


def paired(ax, y, first, second):
    if second is not None:
        ax.barh(y, second-first, left=first, height=.10, color=RUST, alpha=.35)
        ax.plot(second, y, marker="D", color=RUST, ms=4.5)
    ax.plot(first, y, "o", mfc="white", mec=TEAL, ms=5, mew=1.2)


def lane(ax,y,label):
    ax.text(.015,y+.30,label,transform=ax.get_yaxis_transform(),fontsize=TICK_PT,va="center")


def note(ax,s):
    text_at(ax,0,-.43,s,linespacing=1.45)


def mechanism(a,b,m):
    track = m["track_a"]
    c,d = TEAL,RUST
    series = [("Memory − Markov","radial_total_standard_minus_m0_m"),
              ("Frozen − Markov","radial_frozen_minus_m0_m"),
              ("Memory − frozen","radial_feedback_standard_minus_frozen_m")]
    for y,(label,k) in zip((2,1,0),series):
        r = one(track["feedback"],metric=k,model=MODEL)
        x,lo,hi = [float(r[key]) for key in ("estimate","ci95_low","ci95_high")]
        lane(a,y,label)
        a.plot([lo,hi],[y,y],color=c,lw=DATA_LW)
        a.barh(y,x,color=c,alpha=.18,height=.14)
        a.plot(x,y,"o",ms=5,color=d)
    for y in range(3):
        a.vlines(0,y-.31,y+.12,color="#777777",ls="--",lw=GRID_LW,zorder=0)
    a.set(xlim=(-120,1500),ylim=(-.4,2.7),xlabel="Δ 24 h radius (m)")
    a.set_xticks([0, 500, 1000, 1500])
    gamma=one(track["core"],model=MODEL,term="raw_radial_kernel",metric="expected_step_m")
    attention=one(track["hourly"],model=MODEL,hour="24",policy=STANDARD,metric="attention_simulated_mass_l2")
    note(a,f"First-step gamma effect  +{float(gamma['estimate']):.1f} m\nGenerated-key share  {float(attention['estimate']):.1%}\nBoundary exits under freeze  {track['freeze_exit_ratio']:g}×")
    b.axis("off")
    h,dc=m["v2"],m["dc"]
    first = m["v1"]["residual_health"]
    b.set(xlim=(-.035, 1.34), ylim=(-.55, 2.9))
    metrics = [("Within-ring residual SD", "within_ring_std", 1),
               ("Max |Δ logit|", "max_abs_logit_diff", 4),
               ("Saturated fraction (%)", "saturation_frac", 1)]
    for y, (label, key, scale) in zip((2, 1, 0), metrics):
        b.text(0, y+.32, label, fontsize=TICK_PT)
        b.plot([0, 1], [y, y], color="#dadada", lw=GRID_LW)
        for value, color in ((first[key], "#C45A3B"), (h[key], c)):
            x = value / scale
            b.plot(x, y, "o", ms=5, color=color)
            value_label = (format(value, ".0%" if value == 1 else ".1%")
                           if key == "saturation_frac" else format(value, ".3f"))
            b.annotate(value_label, (x,y), xytext=(4,0), textcoords="offset points",
                       va="center", fontsize=TICK_PT, color=color, bbox=dict(facecolor="white", edgecolor="none", pad=0))
    text_at(b,0,-.09,"Uncentered residual",color="#C45A3B")
    text_at(b,0,-.21,"Ring-mean-centered residual",color=c)
    note(b,f"Ring mass error  {h['max_ring_mass_err']:.2e}\n+{dc['dc_offset']:g} offset, max Δ log probability {dc['log_probs_max_diff']:.2e}")


def corridors(a,b,m):
    w=m["wave1"]
    for y,(short,arm) in zip(range(4,-1,-1),ARMS.items()):
        rows=[r for r in w["rollout"] if r["arm"]==arm and r["stratum"]=="All panel"]
        x=float(one(rows,hours="24")["energy_score_m"])
        z=None if short=="TrajDiff" else float(one(rows,hours="72")["energy_score_m"])
        lane(a,y,short)
        paired(a,y,x,z)
    a.set(ylim=(-.3,4.7),xlim=(2400,5250),xlabel="Fair Energy Score (m)")
    a.set_xticks([3000,4000,5000])
    note(a,"Open circle   24 h\nFilled marker   72 h\nAll forecast origins")
    c=TEAL
    records=[]
    for short,arm in list(ARMS.items())[:-1]:
        h=one(w["hii"],arm=arm,hours="72",stratum="Heavy Rain and Idai",clock="matched_fixes",quantile="90")
        p=one(w["policy"],arm=arm,hours="72",stratum="Heavy Rain and Idai",indicator="HII Q90 zone")
        records.append((short,h,p))
    observed={r["observed_rate"] for _,r,_ in records}
    obs,=observed
    b.set(xlim=(0,.75), ylim=(-.52,3.95), xlabel="72 h high-HII exposure (%)")
    b.set_xticks([0,.25,.50,.75], ["0","25","50","75%"])
    b.axvline(float(obs), color=c, ls="--", lw=GRID_LW, zorder=3)
    b.text(float(obs)+.015,3.65,f"Observed {float(obs):.1%}",fontsize=TICK_PT,color=c)
    for y,(short,h,p) in zip((3,2,1,0),records):
        value = float(h["predicted_rate"])
        color = c if short in ("A0","M0") else "#C45A3B"
        b.barh(y,value,height=.22,color=color)
        b.text(value+.012,y,f"{value:.1%}",fontsize=TICK_PT,va="center")
        b.text(.07,y+.20,short,fontsize=TICK_PT)
        b.text(.75,y+.20,f"Brier {float(h['brier']):.3f} · {float(p['false_alarm_km2']):.2f} km²",
               ha="right",fontsize=TICK_PT)
    note(b,"Heavy rain and Idai · matched fixes\nHII 90th percentile · false-alarm area")


def transfer(a,b,m):
    w=m["wave2"]
    species=["Cape Bushbuck","Nyala","Greater Kudu"]
    for y,sp in zip((2,1,0),species):
        r=one(w["paired_radial_effect"],species=sp,arm="M0")
        lane(a,y,f"{sp}   −{r['ES_reduction_pct']:.1f}%")
        paired(a,y,r["frozen"],r["radial"])
    a.set(ylim=(-.4,2.7),xlim=(160,1320),xlabel="24 h Fair Energy Score (m)")
    a.set_xticks([250,750,1250])
    note(a,f"Open circle   elephant prior\nFilled marker   target-species prior\nM0 swap with {w['free_radial_parameters']} free log odds")
    c,d=TEAL,RUST
    cols=["Elephant","Cape Bushbuck","Nyala","Greater Kudu"]
    rows=[("A0","frozen","A0"),("M0","frozen","M0"),("citoMove_MLP","frozen","citoMove"),
          ("iSSF_GLM","frozen","iSSF"),("TrajDiff_24h","frozen","TrajDiff"),
          ("A0","radial","A0 swap"),("M0","radial","M0 swap")]
    b.set(xlim=(-320,2100),ylim=(-.5,7),xlabel="Idai − ordinary wet (m)")
    b.set_xticks([0,1000,2000])
    b.axvline(0,color="#777777",lw=GRID_LW,ls="--")
    for i,(arm,prior,label) in enumerate(rows):
        y=6-i
        b.text(.53,y,label,transform=b.get_yaxis_transform(),fontsize=TICK_PT,va="center")
        for j,sp in enumerate(cols):
            matches=[r for r in w["idai_energy"] if (r["arm"],r["variant"],r["species"])==(arm,prior,sp)]
            if matches:
                b.plot(matches[0]["Idai_minus_wet"], y+(j-1.5)*.25, marker=("o","s","^","D")[j],
                       ms=2.85, mew=.75, mfc=d if j in (0,3) else "white",
                       mec=d if arm=="TrajDiff_24h" else c)
    for x, y, marker, label, color, filled in (
        (.025, -.37, "o", "Elephant", d, True),
        (.51, -.37, "s", "Bushbuck", c, False),
        (.025, -.46, "^", "Nyala", c, False),
        (.51, -.46, "D", "Kudu", d, True),
    ):
        b.scatter(x, y, marker=marker, s=15, facecolors=color if filled else "white",
                  edgecolors=color, transform=b.transAxes, clip_on=False)
        text_at(b,x+.054,y,label)
    text_at(b,0,-.55,f"Peak rainfall  {w['rain']['peak_mm']:.2f} mm")


def verify_marks(index,axes,m):
    a,b=axes
    labels=[t.get_text() for ax in axes for t in ax.texts]
    text="\n".join(labels)
    points=[float(v) for line in a.lines if line.get_marker() not in ("None",None)
            for v in line.get_xdata()]
    def visible(s):
        require(s in text,f"Missing source label {s}")
    expected=[]
    differences = []

    def compare(actual, target, message):
        require(len(actual) == len(target), message)
        diffs = [abs(u-v) for u, v in zip(actual, target, strict=True)]
        require(all(diff == 0.0 for diff in diffs), message)
        differences.extend(diffs)

    if index==0:
        t=m["track_a"]
        cols=("radial_total_standard_minus_m0_m","radial_frozen_minus_m0_m","radial_feedback_standard_minus_frozen_m")
        intervals = []
        for k in cols:
            r=one(t["feedback"],metric=k,model=MODEL)
            expected.append(float(r["estimate"]))
            intervals.extend(float(r[k]) for k in ("ci95_low", "ci95_high"))
        compare([float(x) for line in a.lines if line.get_marker() == "None"
                 for x in line.get_xdata()], intervals, "Radius intervals differ")
        compare([bar.get_width() for bar in a.patches], expected, "Radius bars differ")
        gamma=one(t["core"],term="raw_radial_kernel",metric="expected_step_m",model=MODEL)
        att=one(t["hourly"],model=MODEL,policy=STANDARD,hour="24",metric="attention_simulated_mass_l2")
        visible(f"+{float(gamma['estimate']):.1f} m")
        visible(f"{float(att['estimate']):.1%}")
        visible(f"{t['freeze_exit_ratio']:g}×")
        for k,fmt in zip(("within_ring_std","max_abs_logit_diff","saturation_frac","max_ring_mass_err"),
                         (".5f",".5f",".1%",".2e")):
            if k in ("within_ring_std","max_abs_logit_diff"):
                fmt = ".3f"
            visible(format(m["v2"][k],fmt))
        visible(f"+{m['dc']['dc_offset']:g}")
        visible(f"{m['dc']['log_probs_max_diff']:.2e}")
        plotted = [float(line.get_xdata()[0]) for line in b.lines if line.get_marker()=="o"]
        desired = [row[key]/scale for key,scale in (("within_ring_std",1),("max_abs_logit_diff",4),
                   ("saturation_frac",1)) for row in (m["v1"]["residual_health"],m["v2"])]
        compare(plotted, desired, "Health dot coordinates differ")
        visible("100%")
    elif index==1:
        w=m["wave1"]
        forecast = []
        observed = []
        pairs = []
        for arm in ARMS.values():
            score_rows = [r for r in w["rollout"] if r["arm"] == arm and r["stratum"] == "All panel"]
            first = float(one(score_rows, hours="24")["energy_score_m"])
            if arm==ARMS["TrajDiff"]:
                expected.append(first)
                continue
            second = float(one(score_rows, hours="72")["energy_score_m"])
            expected.extend((second, first))
            pairs.extend((first, second-first))
            h=one(w["hii"],arm=arm,hours="72",stratum="Heavy Rain and Idai",clock="matched_fixes",quantile="90")
            p=one(w["policy"],arm=arm,hours="72",stratum="Heavy Rain and Idai",indicator="HII Q90 zone")
            forecast.append(float(h["predicted_rate"]))
            observed.append(float(h["observed_rate"]))
            for key,fmt in (("predicted_rate",".1%"),("observed_rate",".1%"),("brier",".3f")):
                visible(format(float(h[key]),fmt))
            visible(f"{float(p['false_alarm_km2']):.2f}")
        compare([val for bar in a.patches for val in (bar.get_x(), bar.get_width())],
                pairs, "Forecast score pairs differ")
        compare([bar.get_width() for bar in b.patches], forecast, "Probability bars differ")
        compare(list(b.lines[0].get_xdata()), [observed[0]] * 2, "Observed exposure marker differs")
    else:
        w=m["wave2"]
        pairs = []
        for species in ("Cape Bushbuck", "Nyala", "Greater Kudu"):
            r = one(w["paired_radial_effect"], arm="M0", species=species)
            expected.extend((r["radial"], r["frozen"]))
            pairs.extend((r["frozen"], r["radial"]-r["frozen"]))
            visible(f"−{r['ES_reduction_pct']:.1f}%")
        compare([val for bar in a.patches for val in (bar.get_x(), bar.get_width())],
                pairs, "Transfer score pairs differ")
        idai=[r["Idai_minus_wet"] for r in w["idai_energy"]]
        marks=[float(line.get_xdata()[0]) for line in b.lines if line.get_marker() not in ("None",None)]
        compare(sorted(marks), sorted(idai), "Idai coordinates differ")
        visible(f"{w['rain']['peak_mm']:.2f}")
        visible(f"{w['free_radial_parameters']} free log odds")
    compare(points, expected, "Plotted coordinates differ from frozen estimates")
    return max(differences)


def render(index, master):
    with mpl.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
        fig.subplots_adjust(left=.055, right=.974, bottom=.33, top=.83, wspace=.25)
        for ax, tag, title in zip(axes, "ab", TITLES[index], strict=True):
            ax.set_yticks([])
            ax.text(.145, 1.115, title, transform=ax.transAxes, fontsize=LABEL_PT, va="center")
            ax.text(0, 1.115, tag, transform=ax.transAxes, fontsize=TAG_PT,
                    weight="bold", va="center")
        (mechanism, corridors, transfer)[index](*axes, master)
        difference = verify_marks(index, axes, master)
        fig.savefig(OUTPUT / (NAMES[index] + ".pdf"), metadata={
            "Title": " / ".join(TITLES[index]), "Author": master["author"],
            "CreationDate": None, "ModDate": None,
        })
        plt.close(fig)
        return difference


def main():
    master = json.loads((SOURCE / "canonical_master_metrics.json").read_bytes())
    health = json.loads((SOURCE / "v1_vs_v2_frozen_health_audit.json").read_bytes())
    require(master["frozen_health"] == health, "Frozen health records differ")
    require(master["v1"]["residual_health"] == health["v1"]["residual_health"]
            and master["v2"] == health["v2"]["residual_health"], "Health summaries differ")
    differences = {name: render(index, master) for index, name in enumerate(NAMES)}
    print(json.dumps({"max_abs_data_diff": max(differences.values()), "figures": differences}))


if __name__ == "__main__":
    main()

