import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description="Summarize generalization and draw the probability figures.")
parser.add_argument("--results", type=Path, default=Path("reproduced"))
parser.add_argument("--figures", type=Path, default=Path("reproduced/figures"))
args = parser.parse_args()
SOURCE, FIG, OUT = args.results, args.figures, args.results
FIG.mkdir(parents=True, exist_ok=True)
PARTS = ["outer_1", "outer_2", "outer_3"]
PART_LABELS = ["January to March", "April to June", "July to October"]
MODELS = ("spot", "margin", "full")
COLORS = {"spot": "#446482", "margin": "#B45927", "full": "#047C75", "curve": "#047C75",
          "obs": "#1D2335", "early": "#674C8E"}
LABELS = {"spot": "A  Spot", "margin": "B  Spot + margin", "full": "C  Full futures", "curve": "With curve"}
BINS = np.array([0, .05, .10, .15, .20, .30, .40, .55, .75, 1.0])
HOURS = (1, 2, 3, 4, 5, 6, 8, 10, 12)
WEEK0 = pd.Timestamp("2025-12-29", tz="UTC")
ORIGINS = pd.read_parquet(SOURCE / "origin_scores.parquet")
ENTRIES = pd.read_parquet(SOURCE / "entry_scores.parquet")
SIX = ENTRIES.loc[ENTRIES.arrival.le(18)].copy()
assert len(ORIGINS) == 28462 and ORIGINS.first24.sum() == len(ENTRIES) == 4504
assert len(SIX) == 3397 and SIX.duration.gt(6).sum() == 222
for part in (ORIGINS, ENTRIES, SIX):
    part["month"] = part.origin.dt.month
assert not ORIGINS.duplicated(["origin", "asset", "rank"]).any()
assert not ENTRIES.duplicated(["origin", "asset", "rank"]).any()

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.labelcolor": "#17283b", "text.color": "#17283b",
    "axes.titleweight": "bold", "axes.titlesize": 11,
    "xtick.color": "#38536b", "ytick.color": "#38536b", "axes.grid": True,
    "grid.color": "#e1e8f1", "grid.linewidth": .68, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def save(fig, filename):
    fig.savefig(FIG / f"{filename}.pdf", bbox_inches="tight", pad_inches=.1)
    plt.close(fig)


def interval(frame, base, test, clock):
    loss = pd.DataFrame(dict(base=frame[base], test=frame[test],
                             week=(frame[clock].dt.floor("D") - WEEK0).dt.days // 7))
    weeks = loss.groupby("week")[["base", "test"]].sum().to_numpy()
    sampled = np.random.default_rng(11).integers(len(weeks), size=(4000, len(weeks)))
    ref, fit = weeks[sampled].sum(axis=1).T
    lo, hi = np.quantile(1-fit[ref > 0]/ref[ref > 0], [.0125, .9875])
    return lo, hi, len(weeks)


def paired(frame, base, test):
    reference, fitted = frame[base].mean(), frame[test].mean()
    return reference, fitted, 1-fitted/reference


def record_comparisons(origin, spells, six, group, value):
    sets = (
        ("onset_brier", origin, "spot_brier", "curve_brier", "origin"),
        ("duration_margin_spot", spells, "spot_duration_nll", "margin_duration_nll", "entry_information"),
        ("duration_full_margin", spells, "margin_duration_nll", "full_duration_nll", "entry_information"),
        ("duration_full_spot", spells, "spot_duration_nll", "full_duration_nll", "entry_information"),
        ("six_margin_spot", six, "spot_additional_six_brier", "margin_additional_six_brier", "entry_information"),
        ("six_full_margin", six, "margin_additional_six_brier", "full_additional_six_brier", "entry_information"),
        ("six_full_spot", six, "spot_additional_six_brier", "full_additional_six_brier", "entry_information"),
    )
    for name, frame, base, test, clock in sets:
        ref, fit, skill = paired(frame, base, test)
        lo, hi, weeks = interval(frame, base, test, clock)
        yield dict(grouping=group, group=value, endpoint=name, n=len(frame), ref=ref, fit=fit,
                   skill=skill, lo97_5=lo, hi97_5=hi, weeks=weeks)


def transfer_tables():
    rows = []
    for part in PARTS:
        for asset in ("BTC", "ETH"):
            for rank in ("front", "next"):
                cohort = [x.loc[x.part.eq(part) & x.asset.eq(asset) & x["rank"].eq(rank)] for x in (ORIGINS, ENTRIES, SIX)]
                rows.extend(record_comparisons(*cohort, "joint_stratum", f"{part}/{asset}/{rank}"))
    for month in range(1, 11):
        cohort = [x.loc[x.month.eq(month)] for x in (ORIGINS, ENTRIES, SIX)]
        rows.extend(record_comparisons(*cohort, "month", month))
    comparisons = pd.DataFrame(rows)
    comparisons.to_csv(OUT / "forecast_transfer.csv", index=False)
    mix = []
    strata = comparisons.query("grouping == 'joint_stratum'")
    for endpoint, cells in strata.groupby("endpoint"):
        for name, weights in (("case_weighted", cells.n), ("equal_strata", np.ones(len(cells)))):
            ref = np.average(cells.ref, weights=weights)
            fit = np.average(cells.fit, weights=weights)
            mix.append(dict(endpoint=endpoint, scheme=name, reference=ref, fitted=fit, skill=1-fit/ref,
                            positive_cells=int(cells.skill.gt(0).sum()), n_cells=len(cells),
                            min_cell=cells.skill.min(), max_cell=cells.skill.max()))
    mixture = pd.DataFrame(mix)
    mixture.to_csv(OUT / "stratum_reweighting.csv", index=False)
    for test, reference, score in (("onset_brier","onset","brier"), ("duration_margin_spot","duration","duration_nll"),
                                  ("duration_full_margin","duration","duration_nll"), ("six_full_margin","duration","additional_six_brier")):
        key = {"duration_margin_spot":"margin_vs_spot", "duration_full_margin":"full_vs_margin", "six_full_margin":"full_vs_margin"}
        old = pd.read_csv(SOURCE/f"{reference}.csv").query("group == 'pooled' and score == @score")
        if reference == "duration":
            old = old.loc[old.comparison.eq(key[test]) & old.block_days.eq(7)]
        np.testing.assert_allclose(mixture.loc[(mixture.endpoint == test) & (mixture.scheme == "case_weighted"), "skill"], old.skill, atol=1e-14)
    return comparisons, mixture


def binary(cohort, endpoint, model):
    if endpoint == "onset":
        return cohort[f"{model}_event_probability"].to_numpy(), cohort.first24.to_numpy(dtype=float)
    return cohort[f"{model}_additional_six_probability"].to_numpy(), cohort.duration.gt(6).to_numpy(dtype=float)


def calibration_bins(p, y):
    loc = np.minimum(np.searchsorted(BINS[1:], p, side="right"), len(BINS)-2)
    x = pd.DataFrame(dict(bin=loc, p=p, y=y))
    bins = x.groupby("bin", as_index=False).agg(n=("y", "size"), q=("p", "mean"), r=("y", "mean"))
    return x, bins.assign(left=BINS[bins.bin], right=BINS[bins.bin+1])


def decomposition():
    reliability_rows, rows = [], []
    for endpoint, data, models in (("onset", ORIGINS, ("spot","curve")), ("six_hour", SIX, MODELS)):
        for group, cohort in [("pooled", data), *list(data.groupby("part"))]:
            for name in models:
                p, y = binary(cohort, endpoint, name)
                original, bins = calibration_bins(p, y)
                joint = original.merge(bins, on="bin", validate="many_to_one")
                prevalence = y.mean()
                rel = np.average((bins.q-bins.r)**2, weights=bins.n)
                res = np.average((bins.r-prevalence)**2, weights=bins.n)
                unc = prevalence*(1-prevalence)
                rem = ((joint.p-joint.q)**2-2*(joint.p-joint.q)*(joint.y-joint.r)).mean()
                raw = np.mean((p-y)**2)
                np.testing.assert_allclose(rel-res+unc+rem, raw, atol=2e-15)
                reliability_rows.append(bins.assign(endpoint=endpoint, group=group, model=name))
                rows.append(dict(endpoint=endpoint, group=group, model=name, n=len(y), positives=y.sum(),
                                 obs=prevalence, prediction=p.mean(), brier=raw, reliability=rel,
                                 resolution=res, uncertainty=unc, within_bin=rem))
    rel = pd.concat(reliability_rows, ignore_index=True)
    detail = pd.DataFrame(rows)
    rel.to_csv(OUT/"reliability_by_block.csv", index=False)
    detail.to_csv(OUT/"brier_components.csv", index=False)
    return rel, detail


def horizon_data():
    rows = []
    groups = [("Pooled", ENTRIES)]
    bins = pd.cut(ENTRIES.arrival, [0,4,8,12,16,20,24],
                  labels=["01 to 04","05 to 08","09 to 12","13 to 16","17 to 20","21 to 24"])
    groups.extend(list(ENTRIES.groupby(bins, observed=True)))
    groups.extend(list(ENTRIES.groupby("part")))
    for name, cohort in groups:
        for horizon in HOURS:
            sub = cohort.loc[cohort.arrival.le(24-horizon)]
            if sub.empty:
                continue
            y = sub.duration.gt(horizon).to_numpy(dtype=float)
            for model in MODELS:
                p = sub[f"{model}_survive{horizon}"].to_numpy()
                assert np.isfinite(p).all()
                rows.append(dict(group=name, horizon=horizon, n=len(y), events=int(y.sum()),
                                 model=model, prediction=p.mean(), observed=y.mean(), brier=np.mean((p-y)**2)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT/"survival_by_horizon.csv", index=False)
    return out


def profile_and_risk():
    spells = ENTRIES.copy()
    spells["earliest"] = ~spells.sort_values("origin").duplicated(["asset", "rank", "entry_bar"]).reindex(spells.index)
    rows = []
    for part in PARTS:
        full = spells.loc[spells.part.eq(part)]
        for case, cohort in (("all",full),("unique",full.loc[full.earliest])):
            totals = cohort.arrival.value_counts()
            for hour in range(1,25):
                rows.append(dict(part=part, sample=case, hour=hour, n=len(cohort), entries=totals.get(hour,0),
                                 probability=totals.get(hour,0)/len(cohort)))
    profile = pd.DataFrame(rows)
    profile.to_csv(OUT/"arrival_hour_profile.csv",index=False)
    out = []
    groups = pd.cut(SIX.margin_additional_six_probability, [-.00001,.025,.05,.10,.20,1.0],
                    labels=["<2.5%","2.5 to 5%","5 to 10%","10 to 20%","20% and above"], right=False)
    assert groups.notna().all()
    for group, cohort in SIX.groupby(groups, observed=True):
        y = cohort.duration.gt(6)
        sums = pd.DataFrame(dict(y=y, n=1, week=(cohort.entry_information.dt.floor("D")-WEEK0).dt.days//7))
        weekly = sums.groupby("week")[["y","n"]].sum().to_numpy()
        sampled = np.random.default_rng(11).integers(len(weekly),size=(4000,len(weekly)))
        hits, n = weekly[sampled].sum(axis=1).T
        lo,hi = np.quantile(hits/n,[.0125,.9875])
        for m in MODELS:
            out.append(dict(band=group, model=m, n=len(cohort), events=int(y.sum()),
                            observed=y.mean(), observed_lo97_5=lo, observed_hi97_5=hi,
                            predicted=cohort[f"{m}_additional_six_probability"].mean(),
                            brier=cohort[f"{m}_additional_six_brier"].mean()))
    risk = pd.DataFrame(out)
    risk.to_csv(OUT/"common_risk_bands.csv", index=False)
    return profile, risk


def monthly_probabilities():
    rows = []
    for endpoint, data, models in (
        ("onset", ORIGINS, ("spot", "curve")), ("six_hour", SIX, MODELS),
    ):
        for month, cohort in data.groupby("month"):
            for model in models:
                p, y = binary(cohort, endpoint, model)
                rows.append(dict(endpoint=endpoint, month=month, model=model, n=len(y),
                                 observations=int(y.sum()), observed=y.mean(), prediction=p.mean()))
    pd.DataFrame(rows).to_csv(OUT / "monthly_probabilities.csv", index=False)



def navigation(comparisons):
    months = np.arange(1,11)
    labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct"]
    fig, ax = plt.subplots(2,2,figsize=(10.6,5.8),layout="constrained",sharex=True)
    for target, index, cohort, endpoint, chosen in (
        ("First crossing within 24 hours",(0,0),ORIGINS,"onset",("spot","curve")),
        ("Six complete hours after crossing",(1,0),SIX,"six_hour",MODELS),
    ):
        q=ax[index]
        for m in chosen:
            p=[binary(d,endpoint,m)[0].mean() for _,d in cohort.groupby("month")]
            q.plot(months,100*np.array(p),lw=1.6,marker="o",ms=4,color=COLORS[m],
                   label=("Spot" if m=="spot" else LABELS[m]) if endpoint=="onset" else LABELS[m])
        y=[binary(d,endpoint,chosen[-1])[1].mean() for _,d in cohort.groupby("month")]
        q.plot(months,100*np.array(y),lw=1.8,ls="--",marker="o",ms=4,color=COLORS["obs"],label="Observed")
        q.set_ylabel("Probability (%)")
        q.set_title(("A    " if index[0]==0 else "C    ")+target,loc="left")
        q.legend(ncol=2 if endpoint=="onset" else 1,fontsize=8,loc="upper right")
        q.set_ylim(bottom=0)
    q=ax[0,1]
    score=comparisons.query("grouping=='month'")
    series=score.loc[score.endpoint.eq("onset_brier")]
    values=100*series.skill.to_numpy()
    q.bar(months,values,width=.62,color=np.where(values>=0,COLORS["full"],COLORS["margin"]),alpha=.86)
    q.set_title("B    Onset Brier skill",loc="left")
    q.set_ylabel("Relative reduction (%)")
    q.axhline(0,color="#657689",lw=.9)
    q=ax[1,1]
    for ep,style,label in (("duration_margin_spot","margin","B vs. A"),("duration_full_margin","full","C vs. B")):
        series=score.loc[score.endpoint.eq(ep)]
        q.plot(months,100*series.skill.to_numpy(),marker="o",ms=4,lw=1.65,color=COLORS[style],label=label)
    q.set_title("D    Duration NLL skill",loc="left")
    q.set_ylabel("Relative reduction (%)")
    q.axhline(0,color="#657689",lw=.9)
    q.legend(ncol=2,fontsize=8,loc="lower left")
    for q in ax.flat:
        q.axvspan(.5,3.5,color="#e6edf7",alpha=.45,zorder=0)
        q.axvspan(6.5,10.5,color="#e6edf7",alpha=.45,zorder=0)
        q.set(xticks=months,xticklabels=labels,xlim=(.55,10.45))
    save(fig,"monthly_transfer")


def section_calibration(rel):
    fig, axes = plt.subplots(2,3,figsize=(10.6,6.35),layout="constrained",sharex="row",sharey="row")
    visible=rel.loc[rel.group.isin(PARTS)&rel.n.ge(25)]
    limits=visible.groupby("endpoint")[["q","r"]].max().max(axis=1).map(lambda x: np.ceil((x+.015)*10)/10)
    for i,(end,chosen) in enumerate((("onset",("spot","curve")),("six_hour",MODELS))):
        limit=limits.loc[end]
        for j,(part,title) in enumerate(zip(PARTS,PART_LABELS)):
            ax=axes[i,j]
            ax.plot([0,limit],[0,limit],color="#8999aa",lw=.9,ls="--")
            for name in chosen:
                d=rel.loc[rel.endpoint.eq(end)&rel.group.eq(part)&rel.model.eq(name)&rel.n.ge(25)]
                shown=("Spot" if name=="spot" else LABELS[name]) if end=="onset" else LABELS[name]
                ax.plot(d.q,d.r,color=COLORS[name],lw=1.15,alpha=.74)
                size=(5*d.n.pow(.27)).clip(16,58)
                ax.scatter(d.q,d.r,s=size,color=COLORS[name],edgecolor="white",linewidth=.5,zorder=4,label=shown)
            ax.set(xlim=(0,limit),ylim=(0,limit))
            ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            if i==0:
                ax.set_title(title)
            if j==0:
                ax.set_ylabel("Observed crossing frequency" if i==0 else "Observed six-hour frequency")
            ax.set_xlabel("Mean forecast probability")
            if j==2:
                ax.legend(loc="upper left",fontsize=7.6)
    save(fig,"blocked_reliability")


def skill_transfer(comparisons):
    strata=comparisons.query("grouping=='joint_stratum'")
    domains=["BTC/front","BTC/next","ETH/front","ETH/next"]
    xlabels=["BTC front","BTC next","ETH front","ETH next"]
    ylabels=["Jan to Mar","Apr to Jun","Jul to Oct"]
    panels=(("onset_brier","A    Onset Brier  |  Curve vs. spot"),
            ("duration_margin_spot","B    Duration NLL  |  B vs. A"),
            ("duration_full_margin","C    Duration NLL  |  C vs. B"),
            ("six_full_margin","D    Six-hour Brier  |  C vs. B"))
    maxval=100*strata.loc[strata.endpoint.isin([p[0] for p in panels]),"skill"].abs().max()
    cap=np.ceil(maxval/5)*5
    norm=TwoSlopeNorm(vmin=-cap,vcenter=0,vmax=cap)
    cmap=matplotlib.colormaps["PuOr"]
    fig,axes=plt.subplots(2,2,figsize=(10.4,5.95),layout="constrained")
    for ax,(metric,title) in zip(axes.flat,panels):
        d=strata.loc[strata.endpoint.eq(metric)].set_index("group")
        ordered=d.loc[[f"{part}/{domain}" for part in PARTS for domain in domains]]
        z=100*ordered.skill.to_numpy().reshape(3,4)
        n=ordered.n.to_numpy().reshape(3,4)
        im=ax.imshow(z,norm=norm,cmap=cmap,aspect="auto")
        ax.grid(False)
        ax.set(xticks=range(4),xticklabels=xlabels,yticks=range(3),yticklabels=ylabels)
        ax.set_title(title,loc="left",pad=9)
        for i,j in np.ndindex(z.shape):
            color="white" if abs(z[i,j])>.67*cap else "#182c40"
            ax.text(j,i-.11,f"{z[i,j]:+.2f}%",ha="center",va="center",fontsize=10,fontweight="bold",color=color)
            ax.text(j,i+.18,f"n = {n[i,j]:,}",ha="center",va="center",fontsize=7.4,color=color)
    fig.colorbar(im,ax=axes,pad=.025,shrink=.86,label="Relative reduction (%)")
    save(fig,"stratum_transfer")


def transfer_surface(data):
    times=["01 to 04","05 to 08","09 to 12","13 to 16","17 to 20","21 to 24"]
    panels=(("observed","A    Observed persistence"),("prediction","B    Model B probability"),
            ("gap","C    Model C level error"))
    frame=data.loc[data.group.isin(times)]
    fig,axs=plt.subplots(3,1,figsize=(9.4,8.25),sharex=True,layout="constrained")
    visible_rates=frame.loc[frame.n.ge(40),["observed","prediction"]].to_numpy()
    prob_max=max(50,float(np.ceil(10*visible_rates.max())*10))
    gap_max=100*(frame.loc[frame.n.ge(40),"prediction"]-frame.loc[frame.n.ge(40),"observed"]).abs().max()
    error_cap=max(10,float(np.ceil(gap_max/5)*5))
    for idx,(ax,(field,title)) in enumerate(zip(axs,panels)):
        s=frame.loc[frame.model.eq("margin" if idx<2 else "full")].copy()
        s["gap"]=s.prediction-s.observed
        matrix=100*s.pivot(index="group",columns="horizon",values=field).reindex(index=times,columns=HOURS)
        n=s.pivot(index="group",columns="horizon",values="n").reindex(index=times,columns=HOURS)
        visible=matrix.where(n.ge(40)).to_numpy()
        scheme=matplotlib.colormaps["YlGnBu" if idx<2 else "RdBu"].copy()
        scheme.set_bad("#e9eef4")
        args={"vmin":0,"vmax":prob_max} if idx<2 else {"norm":TwoSlopeNorm(vmin=-error_cap,vcenter=0,vmax=error_cap)}
        hm=ax.imshow(visible,aspect="auto",cmap=scheme,**args)
        ax.set(yticks=np.arange(len(times)),yticklabels=times,xticks=range(len(HOURS)),xticklabels=HOURS)
        ax.set_ylabel("First crossing hour")
        ax.set_title(title,loc="left",pad=8)
        ax.grid(False)
        for i,j in np.ndindex(visible.shape):
            num=visible[i,j]
            if np.isfinite(num):
                ink="white" if (num>.61*prob_max if idx<2 else abs(num)>.61*error_cap) else "#17263b"
                ax.text(j,i,f"{num:+.1f}" if idx==2 else f"{num:.1f}",ha="center",va="center",fontsize=8,color=ink)
        cb=fig.colorbar(hm,ax=ax,pad=.014,aspect=20,fraction=.028)
        cb.set_label("Percentage points" if idx==2 else "Probability (%)",fontsize=8.9)
    axs[-1].set_xlabel("Complete hours after first crossing")
    save(fig,"landmark_surface")


def profile_plot(profile):
    fig,axs=plt.subplots(1,3,figsize=(10.4,3.2),sharey=True,layout="constrained")
    for part,title,ax in zip(PARTS,PART_LABELS,axs):
        z=profile.loc[profile.part.eq(part)&profile["sample"].eq("all")]
        ax.bar(z.hour,100*z.probability,color="#779fbc",width=.86,label="All origins")
        u=profile.loc[profile.part.eq(part)&profile["sample"].eq("unique")]
        ax.plot(u.hour,100*u.probability,color=COLORS["early"],lw=1.4,marker=".",ms=3,label="Unique entry hours")
        ax.set(xlabel="First crossing hour",xticks=(1,6,12,18,24),xlim=(.25,24.75))
        ax.axvspan(18.5,24.5,color="#efe0cb",alpha=.48,zorder=0)
        ax.set_title(title,pad=9)
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    axs[0].set_ylabel("Share of observed crossings")
    axs[2].legend(fontsize=7.7,loc="upper left")
    save(fig,"arrival_profile")


def risk_plot(risk):
    bands=risk.band.drop_duplicates().tolist()
    fig,axs=plt.subplots(2,1,figsize=(9.3,4.55),height_ratios=(3.8,1.4),layout="constrained")
    for panel,ax in enumerate(axs):
        names=bands[:-1] if panel==0 else bands[-1:]
        data=risk.loc[risk.band.isin(names)]
        band=data.drop_duplicates("band")
        y=np.arange(len(band))[::-1]
        for index,name in enumerate(MODELS):
            d=data.loc[data.model.eq(name)]
            ax.plot(100*d.predicted,y+(.21-.15*index),marker=["o","s","D"][index],
                    ls="none",ms=5,color=COLORS[name],label=LABELS[name])
        obs=100*band.observed.to_numpy()
        err=[obs-100*band.observed_lo97_5.to_numpy(),100*band.observed_hi97_5.to_numpy()-obs]
        ax.errorbar(obs,y-.23,xerr=err,fmt="k|",markersize=10,elinewidth=1.15,capsize=3,
                    label="Observed and 97.5% interval")
        ax.set(yticks=y,yticklabels=[f"{b}   (n={n:,})" for b,n in zip(band.band,band.n)],
               xlim=(0,40 if panel==0 else 100),ylim=(-.51,len(band)-.49))
        ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.grid(axis="y",visible=False)
        for pos in y[::2]:
            ax.axhspan(pos-.45,pos+.45,color="#edf4f8",zorder=0)
    axs[0].legend(ncol=2,loc="upper right",fontsize=8.0)
    axs[0].set_title("A    Common risk bands with at least 25 cases",loc="left")
    axs[1].set_title("B    Sparse upper band",loc="left")
    axs[1].set_xlabel("Probability of remaining in stress for six complete hours")
    save(fig,"shared_risk_bands")


def brier_plot(cmp):
    fig,axs=plt.subplots(1,2,figsize=(10.4,3.65),layout="constrained")
    endpoints=(("onset",("spot","curve"),"A    Any first crossing"),
               ("six_hour",MODELS,"B    Six complete hours after crossing"))
    for (ep,models,title),ax in zip(endpoints,axs):
        subset=cmp.loc[cmp.endpoint.eq(ep)&cmp.group.eq("pooled")].set_index("model").loc[list(models)]
        base=subset.iloc[0]
        names=["Reliability","Negative resolution","Within-bin term","Raw Brier change"]
        components=np.column_stack([subset.reliability-base.reliability,-(subset.resolution-base.resolution),
                                    subset.within_bin-base.within_bin,subset.brier-base.brier])*1000
        x=np.arange(len(names))
        for j,name in enumerate(models[1:]):
            off=(j-(len(models)-2)/2)*.3
            lab="Curve vs. spot" if ep=="onset" else f"{['B','C'][j]} vs. A"
            ax.bar(x+off,components[j+1],width=.27,color=COLORS[name],label=lab,alpha=.95)
        ax.axhline(0,color="#657489",lw=.85)
        ax.set(xticks=x,xticklabels=names,ylabel="Difference (Brier points × 1,000)")
        ax.tick_params(axis="x",labelrotation=16,labelsize=8)
        ax.set_title(title,loc="left")
        ax.legend(fontsize=8)
    save(fig,"brier_components")


if __name__ == "__main__":
    comparisons, weights=transfer_tables()
    rel, comp=decomposition()
    horizon=horizon_data()
    profile, risk=profile_and_risk()
    monthly_probabilities()
    navigation(comparisons)
    section_calibration(rel)
    skill_transfer(comparisons)
    transfer_surface(horizon)
    profile_plot(profile)
    risk_plot(risk)
    brier_plot(comp)
