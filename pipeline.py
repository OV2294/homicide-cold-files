"""Cold case study: load, clean, preprocess, train, analyse and build the website."""
import json
import time
import numpy as np
from lime.lime_tabular import LimeTabularExplainer
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, ConfusionMatrixDisplay
import pandas as pd, shap
from sklearn.cluster import KMeans

# ---------- Settings ----------
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "homicide-data.csv"
CLEAN = ROOT / "data" / "cold_cases.csv"
OUT = ROOT / "outputs"
MODEL = OUT / "model.joblib"
CATS = ["City", "VictimRace", "VictimSex", "AgeGroup"]
NUMS = ["MonthNo", "Year"]
TARGET = "Cold"

# ---------- 1. Load ----------
def load_data():
    df = pd.read_csv(RAW, encoding="latin-1")
    print(f"Loaded {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df

# ---------- 2. Clean ----------
def clean(raw):
    d = raw.drop_duplicates(subset="uid")
    date = pd.to_datetime(d.reported_date.astype(str), format="%Y%m%d", errors="coerce")
    age = pd.to_numeric(d.victim_age, errors="coerce")
    group = pd.cut(age, [-1, 12, 17, 30, 59, 120],
        labels=["Child", "Teen", "Young adult", "Adult", "Senior"]).astype(object).fillna("Unknown")
    out = pd.DataFrame({  # victim names are deliberately left out
        "CaseID": d.uid, "Date": date.dt.strftime("%Y-%m-%d"),
        "Year": date.dt.year.astype("Int64"), "MonthNo": date.dt.month.astype("Int64"),
        "Month": date.dt.strftime("%b"), "City": d.city, "State": d.state,
        "Latitude": d.lat, "Longitude": d.lon, "VictimRace": d.victim_race,
        "VictimSex": d.victim_sex, "AgeGroup": group, "Disposition": d.disposition,
        "Cold": (d.disposition != "Closed by arrest").astype(int)})[date.notna()]
    out.to_csv(CLEAN, index=False)
    print(f"Cleaned: {len(out):,} rows, cold rate {out.Cold.mean():.1%}")
    return out

# ---------- 3. Preprocess ----------
def split(df):
    X, y = df[CATS + NUMS].astype({n: int for n in NUMS}), df[TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def preprocessor():
    """Fitted inside each model pipeline, on training data only."""
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATS),
        ("num", StandardScaler(), NUMS)])

# ---------- 4. Train ----------
def train(Xtr, Xte, ytr, yte):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, random_state=42),
        "Random Forest": RandomForestClassifier(150, max_depth=12, min_samples_leaf=5, random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=42)}
    rows, fitted = [], {}
    for name, m in models.items():
        pipe = Pipeline([("prep", preprocessor()), ("model", m)])
        cv = cross_val_score(pipe, Xtr, ytr, cv=3, scoring="roc_auc").mean()
        pipe.fit(Xtr, ytr)
        pred, prob = pipe.predict(Xte), pipe.predict_proba(Xte)[:, 1]
        rows.append({"Model": name, "CV ROC AUC": cv, "Test accuracy": accuracy_score(yte, pred),
                     "Test F1": f1_score(yte, pred), "Test ROC AUC": roc_auc_score(yte, prob)})
        fitted[name] = pipe
        print("Trained", name)
    table = pd.DataFrame(rows).sort_values("CV ROC AUC", ascending=False).round(3)
    table.to_csv(OUT / "model_comparison.csv", index=False)
    print(table.to_string(index=False))
    name = table.Model.iloc[0]   # chosen by cross-validation, not by the test set
    joblib.dump({"name": name, "pipeline": fitted[name]}, MODEL, compress=3)
    ConfusionMatrixDisplay.from_estimator(fitted[name], Xte, yte, display_labels=["Arrest", "Cold"])
    plt.title(name); plt.savefig(OUT / "confusion_matrix.png", dpi=130, bbox_inches="tight"); plt.close()
    return name, fitted[name]

# ---------- 5. Analyse ----------
def patterns(df):
    for col, file in [("City", "city"), ("AgeGroup", "age"), ("Year", "year")]:
        r = df.groupby(col).Cold.mean().mul(100).sort_values().tail(12)
        r.plot.barh(figsize=(8, 5), color="#8b1e1e")
        plt.xlabel("% without arrest"); plt.tight_layout()
        plt.savefig(OUT / f"{file}.png", dpi=130); plt.close()
    cold = df[df.Cold == 1].copy()
    cold["Cluster"] = KMeans(5, n_init=10, random_state=42).fit_predict(pd.get_dummies(cold[CATS]))
    profile = cold.groupby("Cluster")[CATS].agg(lambda s: s.mode()[0])
    profile["Cases"] = cold.Cluster.value_counts().sort_index()
    profile.to_csv(OUT / "profiles.csv")

def explain(pipe, Xte):
    prep, model = pipe["prep"], pipe["model"]
    sample = pd.DataFrame(prep.transform(Xte.sample(500, random_state=42)),
                          columns=prep.get_feature_names_out())
    ex = (shap.LinearExplainer(model, sample) if hasattr(model, "coef_")
          else shap.TreeExplainer(model))
    sv = ex.shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    sv = sv[:, :, 1] if sv.ndim == 3 else sv
    shap.summary_plot(sv, sample, max_display=10, show=False)
    plt.savefig(OUT / "shap.png", dpi=130, bbox_inches="tight"); plt.close()

# ---------- 5b. XAI: LIME, Kernel SHAP vs Tree SHAP ----------
def compare_xai(pipe, Xtr, Xte):
    prep, model = pipe["prep"], pipe["model"]
    names = prep.get_feature_names_out()
    bg = prep.transform(Xtr.sample(50, random_state=42))
    rows = Xte.sample(20, random_state=42)
    Z = prep.transform(rows)
    # Both SHAP methods explain the same output on the same background data.
    # Gradient boosting and logistic regression are explained in log-odds.
    f = model.decision_function if hasattr(model, "decision_function") else (
        lambda a: model.predict_proba(a)[:, 1])
    if hasattr(model, "coef_") or type(model).__name__ == "DecisionTreeClassifier" or type(model).__name__ == "RandomForestClassifier":
        print("Kernel vs Tree SHAP comparison needs the Gradient Boosting model; skipped.")
    else:
        start = time.perf_counter()
        tree = shap.TreeExplainer(model, bg, feature_perturbation="interventional").shap_values(Z)
        t_tree = time.perf_counter() - start
        np.random.seed(42)
        start = time.perf_counter()
        kernel = shap.KernelExplainer(f, bg).shap_values(Z, nsamples=2000, l1_reg=0, silent=True)
        t_kernel = time.perf_counter() - start
        result = pd.DataFrame({"Tree SHAP": np.abs(tree).mean(0), "Kernel SHAP": np.abs(kernel).mean(0)}, index=names)
        # add the one-hot columns back into the six original features
        result["Feature"] = [n.split("__")[1].split("_")[0] for n in names]
        table = result.groupby("Feature").sum().sort_values("Tree SHAP", ascending=False)
        table.to_csv(OUT / "kernel_vs_tree.csv")
        corr = np.corrcoef(tree.ravel(), kernel.ravel())[0, 1]
        summary = (f"Tree SHAP: {t_tree:.2f} s | Kernel SHAP: {t_kernel:.2f} s\n"
                   f"Correlation: {corr:.3f} | Mean absolute difference: {np.abs(tree - kernel).mean():.4f}")
        print(table.round(3), summary, sep="\n")
        (OUT / "kernel_vs_tree.txt").write_text(summary)
        table.plot.barh(figsize=(8, 5), color=["#c1121f", "#555555"])
        plt.gca().invert_yaxis(); plt.xlabel("Summed mean |SHAP| (log-odds)")
        plt.tight_layout(); plt.savefig(OUT / "kernel_vs_tree.png", dpi=130); plt.close()

    # LIME: local explanation of one test case, on the original columns
    cols = list(Xtr.columns)
    levels = {c: sorted(Xtr[c].unique()) for c in CATS}
    encode = lambda d: np.column_stack(
        [pd.Categorical(d[c], levels[c]).codes if c in CATS else d[c] for c in cols]).astype(float)
    def predict(a):
        d = pd.DataFrame(a, columns=cols)
        for c in CATS:
            d[c] = [levels[c][int(i)] for i in d[c]]
        return pipe.predict_proba(d.astype({n: int for n in NUMS}))
    lime = LimeTabularExplainer(encode(Xtr), feature_names=cols, class_names=["Arrest", "Cold"],
        categorical_features=[cols.index(c) for c in CATS],
        categorical_names={cols.index(c): levels[c] for c in CATS},
        discretize_continuous=True, random_state=42)
    case = rows.iloc[[0]]
    exp = lime.explain_instance(encode(case)[0], predict, num_features=6)
    print(case.to_string(index=False))
    print(f"P(cold) = {pipe.predict_proba(case)[0, 1]:.2f}")
    for rule, weight in exp.as_list():
        print(f"  {rule:<40}{weight:+.3f}")
    exp.as_pyplot_figure()
    plt.savefig(OUT / "lime.png", dpi=130, bbox_inches="tight"); plt.close()

# ---------- 6. Website ----------
SITE = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Cold Case Study</title>
<meta name="claude:search" content="A student data science case study on homicides in US cities that ended without an arrest, styled as a dark crime-scene story. Readers scroll through the findings and filter cold case rates by city, victim age and sex.">
<style>
:root{--bg:#0a0506;--card:#14080a;--fg:#f1e6e1;--mut:#b49a96;--red:#c1121f;--tape:#e6b800;color-scheme:dark;box-sizing:border-box;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--fg);font:17px/1.65 Georgia,serif;overflow-x:hidden}
#prog{position:fixed;top:0;left:0;height:calc(4px + env(safe-area-inset-top,0px));background:var(--red);box-shadow:0 0 12px var(--red);z-index:9;width:0}
.hero{min-height:92vh;display:grid;place-content:center;text-align:center;padding:24px;position:relative;overflow:hidden;background:radial-gradient(circle at var(--x,50%) var(--y,35%),#4a060e 0,#16040700 45%),radial-gradient(ellipse at top,#2b070b,#0a0506 70%)}
h1{font-size:clamp(2.6rem,11vw,7rem);line-height:1;letter-spacing:.06em;margin:.2em 0;text-shadow:0 0 30px var(--red);animation:in 1.4s both,flick 6s 2s infinite}
@keyframes in{from{opacity:0;letter-spacing:.4em;filter:blur(12px)}}
@keyframes flick{0%,93%,97%,100%{opacity:1}95%{opacity:.45}}
.eye{font:700 13px monospace;letter-spacing:.4em;color:var(--tape);text-transform:uppercase}
.down{display:inline-block;margin-top:28px;color:var(--fg);border:1px solid var(--red);padding:12px 24px;text-decoration:none;transition:.3s}
.down:hover{background:var(--red);box-shadow:0 0 25px var(--red)}
.tape{background:var(--tape);color:#111;font:700 14px monospace;letter-spacing:.3em;white-space:nowrap;overflow:hidden;padding:7px 0;transform:rotate(-1.5deg) scale(1.03)}
.tape span{display:inline-block;animation:run 30s linear infinite}@keyframes run{to{transform:translateX(-50%)}}
section{max-width:960px;margin:auto;padding:80px 20px 20px}
h2{font-size:clamp(1.8rem,5vw,2.8rem);margin:0 0 18px;border-left:6px solid var(--red);padding-left:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(220px,100%),1fr));gap:16px}
.card{background:var(--card);border:1px solid #3d0d11;border-bottom:4px solid var(--red);padding:20px;min-width:0;transition:transform .3s,box-shadow .3s}
.card:hover{transform:translateY(-5px);box-shadow:0 0 28px #c1121f55}
.card b{display:block;font-size:2.4rem;color:#ff4d5a}
.js .rv{opacity:0;transform:translateY(50px);transition:opacity .8s,transform .8s}.js .rv.on{opacity:1;transform:none}
select{width:100%;padding:12px;background:var(--card);color:var(--fg);border:1px solid #7a1a21;font:inherit}
.row{display:grid;grid-template-columns:minmax(80px,130px) 1fr 54px;gap:10px;align-items:center;font-size:.85rem;margin:7px 0}
.bar{height:12px;background:linear-gradient(90deg,#5c0a10,#ff2e3f);transform-origin:left}
.on .bar{animation:grow 1.1s cubic-bezier(.2,.8,.2,1) both}.js .rv:not(.on) .bar{transform:scaleX(0)}
@keyframes grow{from{transform:scaleX(0)}}
footer{text-align:center;color:var(--mut);padding:60px 20px;font-size:.85rem}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}html{scroll-behavior:auto}.js .rv{opacity:1;transform:none}.js .rv:not(.on) .bar{transform:none}}
</style></head><body><div id="prog"></div>
<header class="hero" id="hero"><div><div class="eye">Case file · 50 US cities</div><h1>COLD<br>CASES</h1>
<p>Which homicides end without an arrest?</p><a class="down" href="#evidence">Open the file ↓</a></div></header>
<div class="tape" aria-hidden="true"><span id="t1"></span></div>
<section id="evidence"><h2 class="rv">The numbers</h2><div class="grid">
<div class="card rv">Homicides<b data-n="52177">52,177</b></div><div class="card rv">Without arrest<b data-n="26504">26,504</b></div><div class="card rv">Cold rate<b data-n="50.8" data-s="%">50.8%</b></div></div></section>
<section><h2 class="rv">Investigate</h2><div class="grid rv"><select id="City" aria-label="City"></select><select id="Age" aria-label="Age group"></select><select id="Sex" aria-label="Victim sex"></select></div><br>
<div class="grid rv" id="kpi"></div></section>
<section><div class="card rv"><h3>Cold rate by year</h3><div id="y"></div></div></section>
<section><div class="card rv"><h3>Highest rates by city (top 10)</h3><div id="c"></div></div></section>
<section><div class="card rv"><h3>By victim age</h3><div id="a"></div></div></section>
<section><h2 class="rv">The method</h2><div class="grid"><div class="card rv"><b>01</b>Load and clean the data</div><div class="card rv"><b>02</b>Group unsolved cases with K-Means</div><div class="card rv"><b>03</b>Train and compare four models</div><div class="card rv"><b>04</b>Explain the best one with SHAP</div></div></section>
<section class="rv"><h2>The verdict</h2><p>Gradient Boosting, the best of four models, reaches 62.6% accuracy (ROC AUC 0.677). The data has nothing on evidence, witnesses or suspects. Recent years had less time for an arrest. Patterns show association, not cause, so this must not be used to prioritise real cases.</p></section>
<footer>Student case study · Data: The Washington Post · “Cold” means not closed by arrest.</footer>
<div class="tape" aria-hidden="true"><span id="t2"></span></div>
<script>
const D=__DATA__,el=i=>document.getElementById(i),ids={City:0,Age:1,Sex:2},names={City:"All cities",Age:"All age groups",Sex:"All sexes"};
for(const k in ids){const s=el(k);s.add(new Option(names[k],""));[...new Set(D.map(r=>r[ids[k]]))].sort().forEach(v=>s.add(new Option(v,v)));s.onchange=draw}
function group(rows,i){const g={};rows.forEach(r=>{const x=g[r[i]]||(g[r[i]]=[0,0]);x[0]+=r[4];x[1]+=r[5]});return Object.entries(g).map(([k,[n,c]])=>[k,100*c/n,n])}
function bars(id,a){el(id).innerHTML=a.map(([k,p,n])=>`<div class="row" title="${n} cases"><span>${k}</span><div><div class="bar" style="width:${p}%"></div></div><span>${p.toFixed(1)}%</span></div>`).join("")||"No cases match."}
function draw(){const f=D.filter(r=>Object.entries(ids).every(([k,i])=>!el(k).value||r[i]===el(k).value));
let n=0,c=0;f.forEach(r=>{n+=r[4];c+=r[5]});
el("kpi").innerHTML=[["Matching cases",n.toLocaleString()],["Cold cases",c.toLocaleString()],["Cold rate",n?(100*c/n).toFixed(1)+"%":"–"]].map(([l,v])=>`<div class="card">${l}<b>${v}</b></div>`).join("");
bars("y",group(f,3));bars("c",group(f,0).sort((a,b)=>b[1]-a[1]).slice(0,10));bars("a",group(f,1))}
draw();
el("t1").textContent=el("t2").textContent="CRIME SCENE · DO NOT CROSS · ".repeat(16);
const still=matchMedia("(prefers-reduced-motion: reduce)").matches;
function count(b){const end=+b.dataset.n,dec=end%1?1:0,t0=performance.now();(function step(t){const p=Math.max(0,Math.min((t-t0)/1500,1));b.textContent=(end*(1-(1-p)**3)).toLocaleString("en-US",{minimumFractionDigits:dec,maximumFractionDigits:dec})+(b.dataset.s||"");if(p<1)requestAnimationFrame(step)})(t0)}
if("IntersectionObserver" in window){document.documentElement.classList.add("js");
const io=new IntersectionObserver(es=>es.forEach(e=>{if(!e.isIntersecting)return;e.target.classList.add("on");const b=e.target.querySelector("[data-n]");if(b&&!still)count(b);io.unobserve(e.target)}),{threshold:.12});
document.querySelectorAll(".rv").forEach(x=>io.observe(x))}
addEventListener("scroll",()=>{const h=document.documentElement;el("prog").style.width=100*h.scrollTop/(h.scrollHeight-h.clientHeight)+"%"},{passive:true});
el("hero").onpointermove=e=>{const r=el("hero").getBoundingClientRect();el("hero").style.setProperty("--x",e.clientX-r.left+"px");el("hero").style.setProperty("--y",e.clientY-r.top+"px")};
</script></body></html>'''

def build_site(d):
    rows=d.groupby(['City','AgeGroup','VictimSex','Year']).Cold.agg(['size','sum']).reset_index().values.tolist()
    (ROOT / "website" / "index.html").write_text(
        SITE.replace("__DATA__", json.dumps(rows, separators=(",", ":"))), encoding="utf-8")

# ---------- Run ----------
if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    df = clean(load_data())
    Xtr, Xte, ytr, yte = split(df)
    name, model = train(Xtr, Xte, ytr, yte)
    patterns(df)
    explain(model, Xte)
    compare_xai(model, Xtr, Xte)
    build_site(df)
    print(f"Done. Best model: {name}. Now run: streamlit run app.py")
