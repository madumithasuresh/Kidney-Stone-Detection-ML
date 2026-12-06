let currentFile=null; let latest=null;

const pages = {
 dashboard:["Dashboard","AI-assisted kidney ultrasound image analysis"],
 analysis:["Image Analysis","Upload and analyze a kidney ultrasound image"],
 preprocess:["Preprocessing","View the latest preprocessing stages"],
 prediction:["Prediction","View the latest classification result"],
 history:["Prediction History","Review this session's results"],
 performance:["Model Performance","Actual evaluation metrics from the test set"],
 about:["About","Project information and methodology"]
};

document.querySelectorAll(".nav").forEach(btn=>btn.addEventListener("click",()=>showPage(btn.dataset.page)));

function showPage(id){
  document.querySelectorAll(".page").forEach(p=>p.classList.remove("active"));
  document.getElementById(id).classList.add("active");
  document.querySelectorAll(".nav").forEach(n=>n.classList.toggle("active",n.dataset.page===id));
  document.getElementById("pageTitle").textContent=pages[id][0];
  document.getElementById("pageSub").textContent=pages[id][1];
  if(id==="history") loadHistory();
  if(id==="performance") loadMetrics();
}

const fileInput=document.getElementById("fileInput");
fileInput.addEventListener("change",e=>{
  currentFile=e.target.files[0];
  if(!currentFile)return;
  const url=URL.createObjectURL(currentFile);
  const img=document.getElementById("preview");
  img.src=url; img.classList.remove("hidden");
  document.getElementById("dropzone").classList.add("hidden");
  document.getElementById("analyzeBtn").disabled=false;
  document.getElementById("analysisMsg").textContent=`Ready: ${currentFile.name}`;
});

document.getElementById("resetBtn").onclick=()=>{
  currentFile=null; fileInput.value="";
  document.getElementById("preview").classList.add("hidden");
  document.getElementById("dropzone").classList.remove("hidden");
  document.getElementById("analyzeBtn").disabled=true;
  document.getElementById("analysisMsg").textContent="";
};

document.getElementById("analyzeBtn").onclick=async()=>{
  if(!currentFile)return;
  const btn=document.getElementById("analyzeBtn");
  btn.disabled=true; btn.textContent="Analyzing...";
  const fd=new FormData(); fd.append("file",currentFile);
  try{
    const r=await fetch("/api/predict",{method:"POST",body:fd});
    const data=await r.json();
    if(!r.ok) throw new Error(data.detail||"Prediction failed");
    latest=data;
    updateResult(data);
    document.getElementById("pOriginal").src=data.original_url;
    document.getElementById("pProcessed").src=data.processed_url;
    document.getElementById("analysisMsg").textContent="Analysis completed successfully.";
    showPage("prediction");
  }catch(e){
    document.getElementById("analysisMsg").textContent=e.message;
  }finally{btn.disabled=false;btn.textContent="Analyze Image";}
};

function updateResult(d){
  document.getElementById("resultLabel").textContent=d.prediction;
  document.getElementById("resultText").textContent=d.prediction==="Stone Detected"?"The model classified the uploaded image as containing a kidney stone.":"The model classified the uploaded image as no visible kidney stone.";
  document.getElementById("confidence").textContent=d.confidence+"%";
  document.getElementById("confidenceBar").style.width=d.confidence+"%";
  document.getElementById("probText").textContent=`Stone ${d.stone_probability}%  •  No Stone ${d.no_stone_probability}%`;
  document.getElementById("interpretation").textContent="This is a machine-learning prediction for the uploaded image. It is not a medical diagnosis.";
}

async function loadHistory(){
  const r=await fetch("/api/history"); const rows=await r.json();
  document.getElementById("historyBody").innerHTML=rows.length?rows.map(x=>`<tr><td>${escapeHtml(x.filename)}</td><td>${x.prediction}</td><td>${x.confidence}%</td></tr>`).join(""):`<tr><td colspan="3">No predictions yet.</td></tr>`;
}
async function clearHistory(){await fetch("/api/history",{method:"DELETE"});loadHistory()}

async function loadMetrics(){
  const area=document.getElementById("metricsArea");
  try{
    const r=await fetch("/api/metrics"); if(!r.ok)throw new Error();
    const m=await r.json(), t=m.test;
    area.innerHTML=[
      ["Accuracy",t.accuracy],["Precision",t.precision],["Recall",t.recall],["F1 Score",t.f1],["ROC-AUC",t.roc_auc]
    ].map(a=>`<div class="card"><small>${a[0].toUpperCase()}</small><strong>${(a[1]*100).toFixed(2)}%</strong><p>Held-out test set</p></div>`).join("");
    const cm=t.confusion_matrix;
    document.getElementById("matrix").innerHTML=`<div class="matrix"><div><b>TN</b><br>${cm[0][0]}</div><div><b>FP</b><br>${cm[0][1]}</div><div><b>FN</b><br>${cm[1][0]}</div><div><b>TP</b><br>${cm[1][1]}</div></div><p class="muted">Selected model: ${m.selected_model}</p>`;
  }catch(e){area.innerHTML='<div class="card"><p>Train the model first with <b>python backend/train.py</b>.</p></div>';document.getElementById("matrix").innerHTML="";}
}
function escapeHtml(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#039;"}[c]));}

async function checkStatus(){
  const r=await fetch("/api/status"); const s=await r.json();
  const p=document.getElementById("statusPill");
  p.textContent=s.model_ready?"Model ready":"Model not trained";
}
checkStatus();
