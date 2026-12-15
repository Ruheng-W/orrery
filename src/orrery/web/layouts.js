// Responsive 2D layout switcher. Keeps selections and analysis spaces intact.
export function layoutControls({S,el,esc,icon,fmt,pop,closeMenu,select,spaceLabel,analysisSpace}){
 const dock=el('layoutDock'),full=el('layoutChoices'),small=el('layoutCompact');
 const brand=el('brand'),actions=el('actions'),help=el('layoutHelp'),dim=el('analysisDim'),copy=el('layoutAnalysisCopy');
 const choices=()=>S.layouts?.[S.m?.id]||[];
 const curDim=()=>{const sp=analysisSpace();return sp?S.m?.capabilities?.dimensions?.[sp]:null};
 const description=o=>o.source_key?`obsm['${o.source_key}']`:o.name;
 const hint=()=>{const d=curDim();return d?`Only positions change. Analysis stays in ${fmt(d)}D ${spaceLabel(analysisSpace())} space.`:'Only 2D screen positions change.'};
 function refresh(){
  if(dock.hidden)return;
  const d=curDim();
  if(d){copy.hidden=false;dim.textContent=fmt(d)}else{copy.hidden=true}
  help.title=hint();
 }
 function explain(){
  const sp=analysisSpace(),d=curDim();
  const names=choices().map(o=>o.name).join(' and ');
  return `<div class="layoutInfo"><strong>2D layout</strong><p>${esc(names||'Layouts')} change only where cells appear on screen.</p>
    <strong>Analysis space</strong><p>Neighbor search, annotation, and subclustering use high-dimensional feature vectors, not 2D plot distances.</p>
    ${d?`<div class="caption">${esc(spaceLabel(sp))} · ${fmt(d)} dimensions</div>`:''}</div>`;
 }
 function position(){
  if(dock.hidden)return;
  const left=Math.ceil(brand.getBoundingClientRect().right)+12;
  const space=actions.getBoundingClientRect().left-left-10;
  dock.removeAttribute('data-below');dock.removeAttribute('data-compact');
  dock.style.left=left+'px';
  if(dock.offsetWidth>space){
   dock.setAttribute('data-compact','');
   if(dock.offsetWidth>space){dock.style.removeProperty('left');dock.setAttribute('data-below','')}
  }
 }
 const observer=new ResizeObserver(position);
 observer.observe(brand);observer.observe(actions);window.addEventListener('resize',position);
 function busy(next){
  dock.setAttribute('aria-busy',String(!!next));
  for(const b of full.children)b.toggleAttribute('data-wait',b.dataset.layout===next);
 }
 function sync(){
  const list=choices(),cur=list.find(o=>o.rev===S.m?.rev);
  dock.hidden=!cur||list.length<2;busy();
  if(dock.hidden)return;
  refresh();
  dock.dataset.kind=cur.id==='umap'?'umap':'meridian';
  if(full.dataset.atlas!==S.m.id){
   full.dataset.atlas=S.m.id;
   full.innerHTML=list.map(o=>`<button data-layout="${esc(o.id)}" title="${esc(description(o))} · Only positions change, not the analysis space.">${esc(o.name)}</button>`).join('');
   for(const b of full.children)b.onclick=()=>select(b.dataset.layout);
  }
  for(const b of full.children)b.setAttribute('aria-pressed',String(b.dataset.layout===cur.id));
  small.innerHTML=esc(cur.name)+icon('chevron');small.setAttribute('aria-label',`2D layout: ${cur.name}`);
  position();
 }
 full.onkeydown=e=>{
  if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;
  e.preventDefault();e.stopPropagation();const buttons=[...full.children];
  const n=e.key==='Home'?0:e.key==='End'?buttons.length-1:(buttons.indexOf(e.target)+(e.key==='ArrowLeft'?-1:1)+buttons.length)%buttons.length;
  buttons[n].focus();buttons[n].click();
 };
 help.onclick=()=>pop(help,explain());
 small.onclick=()=>{
  const items=choices().map(o=>`<button class="item layoutItem" data-layout="${esc(o.id)}" aria-pressed="${o.rev===S.m.rev}"><span class="copy"><strong>${esc(o.name)}</strong><small>${esc(description(o))}</small></span>${o.rev===S.m.rev?icon('check'):''}</button>`).join('');
  if(pop(small,`<div class="layoutInfo">${esc(hint())}</div>${items}`)){
   el('popup').querySelectorAll('[data-layout]').forEach(b=>b.onclick=()=>{closeMenu();small.focus({preventScroll:true});select(b.dataset.layout)});
  }
 };
 return {sync,busy,refresh};
}
