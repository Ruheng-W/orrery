// Optional Bring-Your-Own-Key (BYOK) Jarvis co-pilot.
export function createJarvis(u){
 const {S,el,esc,fmt,pretty,icon,row,body,scope,bounds,zoom,api,panel,runOp,refNow,colorBy,numericColor,setFilters,flyGroup,searchHits,home,fail,can}=u;
 let pending=null,draft='';
 const layoutName=()=>S.layouts?.[S.m.id]?.find(o=>o.rev===S.m.rev)?.name;
 function context(){
  if(S.mode!=='jarvis'||!el('chatScope'))return;
  const sel=S.ab[S.active];
  const title=S.focus==='cell'&&S.cell?u.cellLabel(S.cell):sel?`Selection ${S.active?'B':'A'} · ${fmt(sel.cells)}`:S.layer?.name||S.m.fields[S.by]?.name;
  el('chatScope').textContent=`${S.m.name}${layoutName()?' · '+layoutName():''} · ${zoom().toFixed(1)}×`;
  el('chatStats').textContent=`${fmt(S.view?.cells??S.m.cells)} cells in view · ${title}`;
 }
 function promptExamples(){
  if(S.ab.every(Boolean))return ['Compare A and B',...(can('markers')?['Find marker genes for A versus B']:[])];
  if(S.ab[S.active])return [...(can('markers')?['Find marker genes for my selection']:[]),...(can('programs')?['Extract gene programs']:[]),...(can('subcluster')?['Fit a fresh UMAP and subcluster it']:[])];
  return ['What cell types dominate this view?',...(can('expression')?['Show top expressed genes']:[]),'Reset the camera'];
 }
 function open(question=''){
  if(!S.m)return;
  if(el('jarvisText'))draft=el('jarvisText').value;
  const cfg=S.copilot||{configured:false};
  const byok=cfg.configured?'':`<div id="byokHint"><strong>Bring Your Own Key (optional)</strong><p style="margin:6px 0 0">Set <code>GEMINI_API_KEY</code>, <code>OPENAI_API_KEY</code>, or <code>ANTHROPIC_API_KEY</code> before launching <code>orrery</code> to chat with Jarvis. All map, gene, UMAP, and BLAST tools work 100% offline without a key.</p></div>`;
  panel('jarvis','Jarvis','spark',`<div class="contextReadout"><div class="overline" id="chatScope"></div><div class="caption" id="chatStats"></div></div>
    ${byok}<div id="chat" role="log" aria-live="polite"></div><section id="suggestions"><h3>Explore this view</h3><div id="prompts"></div></section>`,
   `<form id="askForm" class="askbar"><textarea id="jarvisText" rows="1" autocomplete="off" aria-label="Ask Jarvis" maxlength="4000" placeholder="${cfg.configured?'Ask about this view…':'Set an API key to enable Jarvis…'}"></textarea><button class="iconbtn primary" id="askSend" aria-label="Send">${icon('send')}</button></form>
    <div class="aiNote">${cfg.configured?`Using ${esc(cfg.provider)} (${esc(cfg.model)}) with summary counts only.`:'Zero data leaves your machine when no API key is configured.'}</div>`);
  context();
  const text=el('jarvisText');text.value=draft;
  text.oninput=()=>{draft=text.value;text.style.height='auto';text.style.height=Math.min(118,text.scrollHeight)+'px'};
  text.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();el('askForm').requestSubmit()}};
  el('askForm').onsubmit=e=>{e.preventDefault();let q=text.value.trim();if(q&&!pending){text.value='';text.oninput();ask(q)}};
  refresh();text.focus({preventScroll:true});
  if(question)ask(question);
 }
 function refresh(){
  if(S.mode!=='jarvis'||!el('chat'))return;
  context();
  const chat=el('chat');
  chat.innerHTML=S.log.map((turn,i)=>{
   const outcome=(turn.outcomes||[]).map((o,j)=>o.entry?`<button class="item resultLink" data-turn="${i}" data-out="${j}"><span class="copy"><strong>${esc(o.title)}</strong><small>${esc(o.summary)}</small></span>${icon('arrow')}</button>`:`<div class="receipt">${icon('check')}<span>${esc(o.summary)}</span></div>`).join('');
   return `<section class="chatTurn"><div class="question">${esc(turn.question)}</div>
    ${turn.answer?`<div class="answer">${esc(turn.answer)}</div>`:''}
    ${turn.sources?.length?`<details class="sources"><summary>${turn.sources.length} context items</summary>${turn.sources.map(s=>row(s.label,s.value)).join('')}</details>`:''}
    ${outcome}
    ${turn.error?`<div class="chatError"><span>${esc(turn.error)}</span></div>`:''}
    ${turn===pending?`<div class="doing"><i class="spinner"></i><span id="replyWait">${esc(turn.progress||'Thinking…')}</span></div>`:''}</section>`;
  }).join('');
  chat.querySelectorAll('[data-turn]').forEach(b=>b.onclick=()=>{
   const action=S.log[+b.dataset.turn].outcomes[+b.dataset.out];
   u.showResult(action.entry);
  });
  const examples=promptExamples();el('suggestions').hidden=!!S.log.length||!!pending||!S.copilot?.configured;
  el('prompts').innerHTML=examples.map((p,i)=>`<button class="item" data-chat-prompt="${i}"><span class="copy">${esc(p)}</span>${icon('arrow')}</button>`).join('');
  el('prompts').querySelectorAll('button').forEach((b,i)=>b.onclick=()=>ask(examples[i]));
  el('askSend').disabled=!!pending;
  requestAnimationFrame(()=>{if(S.mode==='jarvis')body.scrollTop=body.scrollHeight});
 }
 const clean=x=>String(x??'').toLowerCase().trim().replaceAll('_',' ').replace(/\s+/g,' ');
 async function apply(action){
  const {kind,value}=action;
  if(kind==='fit'){setFilters({});home();return {summary:'Full map · filters cleared'}}
  if(kind==='color'){
   const fields={...S.m.fields,...S.m.numeric},k=Object.keys(fields).find(k=>clean(k)===clean(value)||clean(fields[k].name)===clean(value));
   if(!k)throw Error(`No layer matching “${value}”.`);
   if(S.m.fields[k])colorBy(k);else numericColor(k);
   return {summary:`Color · ${fields[k].name}`};
  }
  if(kind==='fly'||kind==='filter'){
   if(kind==='filter'&&(!value||['all','clear','reset'].includes(clean(value)))){setFilters({});return {summary:'Filters cleared'}}
   const hit=searchHits(value)[0];if(!hit)throw Error(`No group matching “${value}”.`);
   if(kind==='filter')setFilters({[hit.k]:[hit.p.id]});
   flyGroup(hit.k,hit.p.id);return {summary:`${hit.term} · ${fmt(hit.p.count)} cells`};
  }
  if(kind==='gene'){
   const lookup=await api('genes',{...scope(),q:value});const g=lookup.results[0];
   if(!g)throw Error(`No gene matching “${value}”.`);
   const entry=await runOp('expression',{},{genes:[g.gene]},true);
   return {title:'Gene expression',summary:entry.summary,entry};
  }
  if(['blast','annotation','subcluster','markers','programs','compare'].includes(kind)){
   const ref=kind==='compare'?{}:refNow();
   const entry=await runOp(kind,ref,kind==='programs'?{n:5}:{},true);
   return {title:u.actionNames[entry.kind],summary:entry.summary,entry};
  }
  throw Error(`Unsupported action: ${kind}`);
 }
 async function ask(question){
  if(pending||!question)return;
  const turn={question,outcomes:[],progress:'Reading map context…'};
  S.log.push(turn);pending=turn;refresh();
  try{
   const reply=await api('jarvis',{...scope(),bounds:bounds(),question});
   if(reply.error)throw Error(reply.error);
   turn.answer=reply.answer;turn.sources=reply.sources;
   for(const action of (reply.actions||[])){
    const outcome=await apply(action);turn.outcomes.push(outcome);refresh();
   }
  }catch(e){turn.error=e.message}
  finally{pending=null;refresh()}
 }
 return {open,context,refresh,ask};
}
