"""
Web UI for the loan approval model.

    pip install flask pandas numpy scikit-learn joblib
    python loan_approval_ml_v2.py      # trains and creates loan_model.joblib
    python app.py                     # then open http://127.0.0.1:5000
"""
import io

import pandas as pd
from flask import Flask, Response, jsonify, request

from loan_approval_ml_v2 import MODEL_PATH, load_bundle, predict, predict_one

app = Flask(__name__)
bundle = load_bundle(MODEL_PATH)


@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.get("/api/meta")
def meta():
    return jsonify({"schema": bundle["schema"], "report": bundle["report"],
                    "examples": bundle["examples"]})


@app.post("/api/predict")
def api_predict():
    data = request.get_json(force=True) or {}
    try:
        return jsonify(predict_one(bundle, data))
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400


@app.post("/api/batch")
def api_batch():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file uploaded"}), 400
    try:
        df = pd.read_csv(f)
        out = predict(df, bundle)
    except Exception as e:  # bad CSV
        return jsonify({"error": f"Could not score file: {e}"}), 400
    counts = out["decision"].value_counts().to_dict()
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    return jsonify({"rows": len(out), "counts": counts, "csv": buf.getvalue(),
                    "preview": out.head(8).fillna("").astype(str).to_dict("records")})


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan Approval Predictor</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--text:#1b1f24;--muted:#667085;--line:#e4e7ec;
--accent:#2f5bea;--good:#12805c;--goodbg:#e3f6ee;--bad:#c0392b;--badbg:#fdeaea;--bar:#e9ecf2}
@media (prefers-color-scheme:dark){:root{--bg:#0f1218;--card:#181c25;--text:#eceff4;
--muted:#9aa3b2;--line:#2a303c;--accent:#7b9bff;--good:#4cd4a0;--goodbg:#12302a;
--bad:#ff7b6e;--badbg:#3a1c1c;--bar:#262c38}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);
font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{padding:22px 20px 6px;max-width:1000px;margin:auto}
h1{margin:0;font-size:22px} .sub{color:var(--muted);margin:2px 0 0;font-size:13px}
nav{display:flex;gap:6px;max-width:1000px;margin:14px auto 0;padding:0 20px}
nav button{background:none;border:1px solid var(--line);color:var(--muted);padding:8px 14px;
border-radius:999px;cursor:pointer;font:inherit}
nav button.on{background:var(--accent);border-color:var(--accent);color:#fff}
main{max-width:1000px;margin:14px auto 40px;padding:0 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px;margin-bottom:16px}
.card h2{margin:0 0 12px;font-size:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}
label{display:block;font-size:12px;color:var(--muted);margin-bottom:3px;text-transform:capitalize}
input,select{width:100%;padding:9px 10px;border:1px solid var(--line);border-radius:8px;
background:var(--bg);color:var(--text);font:inherit}
.row{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px}
.btn{background:var(--accent);color:#fff;border:0;padding:10px 18px;border-radius:9px;
cursor:pointer;font:inherit;font-weight:600}
.btn.alt{background:none;color:var(--accent);border:1px solid var(--accent)}
.hidden{display:none}
.badge{display:inline-block;padding:6px 16px;border-radius:999px;font-weight:700;font-size:18px}
.ok{background:var(--goodbg);color:var(--good)} .no{background:var(--badbg);color:var(--bad)}
.meter{position:relative;height:14px;background:var(--bar);border-radius:99px;margin:18px 0 6px}
.fill{height:100%;border-radius:99px}
.mark{position:absolute;top:-5px;width:2px;height:24px;background:var(--text)}
.small{font-size:12px;color:var(--muted)}
.bars .r{display:grid;grid-template-columns:150px 1fr 60px;gap:8px;align-items:center;margin:7px 0;font-size:13px}
.bars .t{background:var(--bar);height:10px;border-radius:99px;overflow:hidden}
.bars .t i{display:block;height:100%;border-radius:99px}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:10px}
.tile{border:1px solid var(--line);border-radius:10px;padding:10px}
.tile b{display:block;font-size:20px}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
.scroll{overflow-x:auto}
.err{color:var(--bad);margin-top:10px}
@media(max-width:520px){.bars .r{grid-template-columns:105px 1fr 52px}}
</style></head><body>
<header><h1>Loan Approval Predictor</h1>
<p class="sub" id="sub">Loading model...</p></header>
<nav>
<button class="on" data-tab="check">Check applicant</button>
<button data-tab="batch">Batch CSV</button>
<button data-tab="report">Model report</button>
</nav>
<main>
<section id="tab-check">
 <div class="card"><h2>Applicant details</h2>
  <div class="grid" id="form"></div>
  <div class="row">
   <button class="btn" id="go">Predict</button>
   <button class="btn alt" id="ex1">Load strong example</button>
   <button class="btn alt" id="ex2">Load weak example</button>
  </div>
  <div class="err" id="err"></div>
 </div>
 <div class="card hidden" id="result"></div>
</section>

<section id="tab-batch" class="hidden">
 <div class="card"><h2>Score many applicants</h2>
  <p class="small">Upload a CSV with the same columns as the form (no target column needed).
  You get back a CSV with approval probability and decision.</p>
  <div class="row"><input type="file" id="file" accept=".csv">
  <button class="btn" id="score">Score file</button></div>
  <div class="err" id="berr"></div>
  <div id="bout"></div>
 </div>
</section>

<section id="tab-report" class="hidden"></section>
</main>

<script>
let META=null;
const $=s=>document.querySelector(s);
const nice=s=>s.replace(/_/g,' ');
const pct=(x,d=1)=>(x*100).toFixed(d)+'%';
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('nav button').forEach(x=>x.classList.toggle('on',x===b));
  ['check','batch','report'].forEach(t=>$('#tab-'+t).classList.toggle('hidden',t!==b.dataset.tab));
});

function buildForm(){
  $('#form').innerHTML=META.schema.map(f=>{
    if(f.type==='number'){
      const step=f.integer?1:'any', min=f.min>=0?'min="0"':'';
      return `<div><label>${esc(nice(f.name))}</label>
      <input type="number" id="f_${f.name}" step="${step}" ${min} value="${f.median}"></div>`;
    }
    return `<div><label>${esc(nice(f.name))}</label><select id="f_${f.name}">`+
      f.choices.map(c=>`<option ${c===f.mode?'selected':''}>${esc(c)}</option>`).join('')+`</select></div>`;
  }).join('');
}
function fill(row){
  META.schema.forEach(f=>{const el=$('#f_'+f.name);
    const v=row[f.name]; if(el && v!==null && v!==undefined) el.value=v;});
}
function collect(){
  const d={}; META.schema.forEach(f=>{d[f.name]=$('#f_'+f.name).value;}); return d;
}

async function predict(){
  $('#err').textContent='';
  const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(collect())});
  const j=await r.json();
  if(!r.ok){$('#err').textContent=j.error||'Error';return;}
  const ok=j.decision==='APPROVE', p=j.probability, t=j.threshold;
  const max=Math.max(...j.factors.map(f=>Math.abs(f.impact)),0.01);
  const factors=j.factors.map(f=>{
    const w=Math.max(2,Math.abs(f.impact)/max*100), good=f.impact>=0;
    const val=typeof f.value==='number'?(+f.value.toFixed(2)):f.value;
    return `<div class="r"><span title="value: ${esc(val)}">${esc(nice(f.feature))}</span>
    <div class="t"><i style="width:${w}%;background:${good?'var(--good)':'var(--bad)'}"></i></div>
    <span style="color:${good?'var(--good)':'var(--bad)'}">${f.impact>=0?'+':''}${(f.impact*100).toFixed(1)} pts</span></div>`;}).join('');
  const el=$('#result'); el.classList.remove('hidden');
  el.innerHTML=`<h2>Result</h2>
   <span class="badge ${ok?'ok':'no'}">${ok?'Approve':'Reject'}</span>
   <span class="small" style="margin-left:10px">approval probability <b style="color:var(--text)">${pct(p)}</b></span>
   <div class="meter"><div class="fill" style="width:${p*100}%;background:${ok?'var(--good)':'var(--bad)'}"></div>
   <div class="mark" style="left:${t*100}%"></div></div>
   <div class="small">Black line = approval cut-off (${pct(t,0)}), set by the cost of bad approvals vs. missed good loans.</div>
   <h2 style="margin-top:18px">Why? <span class="small">(change in probability vs. a typical applicant)</span></h2>
   <div class="bars">${factors}</div>`;
}

async function score(){
  $('#berr').textContent=''; $('#bout').innerHTML='';
  const f=$('#file').files[0]; if(!f){$('#berr').textContent='Choose a CSV file first.';return;}
  const fd=new FormData(); fd.append('file',f);
  const r=await fetch('/api/batch',{method:'POST',body:fd}); const j=await r.json();
  if(!r.ok){$('#berr').textContent=j.error;return;}
  const cols=Object.keys(j.preview[0]||{});
  const blob=new Blob([j.csv],{type:'text/csv'}); const url=URL.createObjectURL(blob);
  $('#bout').innerHTML=`<p><b>${j.rows}</b> applicants scored &middot; approve: <b>${j.counts.APPROVE||0}</b>
   &middot; reject: <b>${j.counts.REJECT||0}</b></p>
   <p><a class="btn" style="display:inline-block;text-decoration:none" href="${url}" download="predictions.csv">Download results</a></p>
   <div class="scroll"><table><tr>${cols.map(c=>`<th>${esc(c)}</th>`).join('')}</tr>
   ${j.preview.map(r=>`<tr>${cols.map(c=>`<td>${esc(r[c])}</td>`).join('')}</tr>`).join('')}</table></div>`;
}

function bars(obj,fmt,color){
  const e=Object.entries(obj), max=Math.max(...e.map(x=>Math.abs(x[1])),1e-9);
  return '<div class="bars">'+e.map(([k,v])=>`<div class="r"><span>${esc(nice(k))}</span>
   <div class="t"><i style="width:${Math.max(2,Math.abs(v)/max*100)}%;background:${color}"></i></div>
   <span>${fmt(v)}</span></div>`).join('')+'</div>';
}
function report(){
  const r=META.report, m=r.metrics;
  const tile=(l,v)=>`<div class="tile"><span class="small">${l}</span><b>${v}</b></div>`;
  const imp=Object.fromEntries(Object.entries(r.importance).slice(0,8));
  const fair=r.fairness.length?`<div class="scroll"><table><tr><th>Attribute</th><th>Group</th><th>n</th>
   <th>Actual approval</th><th>Model approval</th></tr>`+r.fairness.map(x=>`<tr><td>${esc(nice(x.attribute))}</td>
   <td>${esc(x.group)}</td><td>${x.n}</td><td>${pct(x.actual_approval,0)}</td><td>${pct(x.model_approval,0)}</td></tr>`).join('')
   +`</table></div><p class="small">Large gaps between groups are a prompt to investigate, not proof of bias.</p>`:'<p class="small">No groups to report.</p>';
  $('#tab-report').innerHTML=`
  <div class="card"><h2>Selected model: ${esc(r.model_name)} (calibrated)</h2>
   <div class="tiles">${tile('ROC-AUC',m.roc_auc.toFixed(3))}${tile('PR-AUC',m.pr_auc.toFixed(3))}
   ${tile('Accuracy',pct(m.accuracy,0))}${tile('Precision',pct(m.precision,0))}${tile('Recall',pct(m.recall,0))}
   ${tile('F1',m.f1.toFixed(2))}${tile('Brier',m.brier.toFixed(3))}</div>
   <p class="small">Cut-off ${pct(r.threshold,0)}. Cost per applicant on the test set: ${m.cost_at_threshold.toFixed(2)}
   vs ${m['cost_at_0.5'].toFixed(2)} with a plain 50% cut-off (bad approval = ${r.cost_fp}, missed good loan = ${r.cost_fn}).</p></div>
  <div class="card"><h2>Algorithm comparison (CV ROC-AUC)</h2>${bars(r.cv_scores,v=>v.toFixed(3),'var(--accent)')}</div>
  <div class="card"><h2>What drives decisions</h2>${bars(imp,v=>v.toFixed(3),'var(--accent)')}
   <p class="small">Drop in ROC-AUC when a feature is shuffled.</p></div>
  <div class="card"><h2>Fairness check</h2>${fair}</div>`;
}

(async()=>{
  const r=await fetch('/api/meta'); META=await r.json();
  const rep=META.report;
  $('#sub').textContent=`${rep.model_name} · ROC-AUC ${rep.metrics.roc_auc.toFixed(3)} · trained on ${rep.n_train} applicants`;
  buildForm(); report();
  $('#go').onclick=predict; $('#score').onclick=score;
  $('#ex1').onclick=()=>{fill(META.examples.likely_approve);predict();};
  $('#ex2').onclick=()=>{fill(META.examples.likely_reject);predict();};
})();
</script></body></html>
"""

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
