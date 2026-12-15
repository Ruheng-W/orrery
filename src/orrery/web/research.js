// Result renderer & glowing neighbor arcs for BLAST, annotation, and label transfer.
export function createResearch(ui){
 const {S,el,esc,icon,fmt,pretty,pct,sig,row,screen,travel,repaint,fail,runOp,flyHit,body,swatch}=ui;
 let highlighted=null;
 const hint=s=>`<p class="caption">${esc(s)}</p>`;
 function distribution(counts){
  const entries=Object.entries(counts||{}).sort((a,b)=>b[1]-a[1]),n=entries.reduce((sum,[,v])=>sum+v,0);
  if(!n)return '';
  return `<div class="partners">${entries.slice(0,5).map(([label,c])=>`<div class="partner"><span title="${esc(pretty(label))}">${esc(pretty(label))}</span><i><b style="width:${100*c/n}%"></b></i><small>${fmt(c)} / ${fmt(n)}</small></div>`).join('')}</div>`;
 }
 function frame(){
  if(!S.mark||!S.links.length)return;
  const list=[S.mark,...S.links],xs=list.map(p=>p.x),ys=list.map(p=>p.y),x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
  const w=S.width,h=S.height,bottom=el('drawer').getBoundingClientRect();
  const phone=innerWidth<=700||innerHeight<=580;
  const top=phone?65:86,low=phone&&!el('drawer').hidden?bottom.top-12:h-70;
  const left=!phone&&w>640?el('legend').getBoundingClientRect().right+18:20;
  const right=w-(phone?18:73),availH=Math.max(65,low-top);
  const scale=Math.min(S.fit*245,(right-left)*.88/Math.max(.0001,x1-x0),availH*.82/Math.max(.0001,y1-y0));
  travel((x0+x1)*.5+(w-left-right)/(2*scale),(y0+y1)*.5+(h-low-top)/(2*scale),scale/S.fit,700,false);
 }
 function link(ans,hits=ans.hits||[],opts={}){
  if(ans.target?.rev!==S.m.rev)return;
  const p=ans.anchor;
  if(p){
   const first=p.n===1&&S.cell?.row===p.row?S.cell:null;
   S.mark=first||{x:p.x,y:p.y,origin:p,label:p.n===1?'Query cell':`${fmt(p.n)} selected`};
  }
  if(!S.mark)return;
  S.links=hits.map((h,i)=>({...h,order:i+1,cross:h.same_group===false}));
  highlighted=null;
  if(opts.fit&&S.links.length)frame();
  repaint();
 }
 function paint(ctx,x,y,w,h,moving){
  if(!S.links.length)return;
  const badges=[];
  ctx.save();ctx.lineCap='round';ctx.lineJoin='round';
  const visible=S.links.map((pt,i)=>{const [u,v]=screen(pt.x,pt.y);return {pt,i,u,v,lit:highlighted===i}});
  if(highlighted!=null)visible.sort((a,b)=>Number(a.lit)-Number(b.lit));
  for(const {pt,i,u,v,lit} of visible){
   const dx=u-x,dy=v-y,len=Math.hypot(dx,dy),angle=len>0?Math.atan2(dy,dx):0;
   if(!Number.isFinite(len)||len<1)continue;
   const bend=Math.min(145,len*(.125+.024*(i%4)));
   const mx=(x+u)/2+Math.sin(angle)*bend,my=(y+v)/2-Math.cos(angle)*bend;
   if(Math.max(x,u,mx)<-25||Math.min(x,u,mx)>w+25||Math.max(y,v,my)<-25||Math.min(y,v,my)>h+25)continue;
   const ink=pt.cross?'#ffca82':'#86ddff';
   ctx.globalAlpha=highlighted!=null&&!lit?.3:lit?1:.89;
   ctx.beginPath();ctx.moveTo(x,y);ctx.quadraticCurveTo(mx,my,u,v);
   ctx.strokeStyle='#05091885';ctx.lineWidth=lit?5:3.2;ctx.stroke();
   if(!moving){ctx.strokeStyle=ink+'3c';ctx.lineWidth=lit?10:5.2;ctx.stroke()}
   const gradient=ctx.createLinearGradient(x,y,u,v);
   gradient.addColorStop(0,'#faf9ffb3');gradient.addColorStop(.34,ink+'c5');gradient.addColorStop(1,ink);
   ctx.strokeStyle=gradient;ctx.lineWidth=lit?2.5:i<3?1.55:1.1;ctx.stroke();
   if(u<-16||u>w+16||v<-16||v>h+16)continue;
   ctx.beginPath();ctx.arc(u,v,lit?8:4,0,Math.PI*2);ctx.fillStyle='#0b1225';ctx.fill();ctx.strokeStyle=ink;ctx.lineWidth=lit?2:1.35;ctx.stroke();
   ctx.beginPath();ctx.arc(u,v,lit?3:1.7,0,Math.PI*2);ctx.fillStyle=ink;ctx.fill();
   if(!moving&&pt.order&&(lit||i<6)&&len>30&&(lit||badges.every(b=>Math.hypot(b.u-u,b.v-v)>26)))badges.push({u,v,n:pt.order,ink,lit});
  }
  ctx.textAlign='center';ctx.textBaseline='middle';ctx.font='600 10px Inter, sans-serif';
  for(const {u,v,n,ink,lit} of badges){
   ctx.globalAlpha=highlighted==null||lit?1:.3;
   ctx.beginPath();ctx.arc(u,v,lit?12:9.5,0,Math.PI*2);ctx.fillStyle=lit?ink:'#0a1022';ctx.fill();ctx.strokeStyle=ink;ctx.lineWidth=1.2;ctx.stroke();ctx.fillStyle=lit?'#0a1022':'#fff';ctx.fillText(n,u,v+.6);
  }
  ctx.restore();
 }
 function hitsList(hits){
  return hits.map((h,i)=>`<button class="item hit" data-hit="${i}" aria-label="Fly to ${esc(pretty(h.label))} · cosine ${sig(h.similarity)}" title="Fly to row ${fmt(h.row)} · cosine ${sig(h.similarity)}">
    <span class="rank ${h.same_group===false?'other':''}">${i+1}</span><span class="copy"><strong>${esc(pretty(h.label))}</strong>${h.group&&h.group!==h.label?`<span class="hitSpecies">${esc(pretty(h.group))}</span>`:''}<small>Row ${fmt(h.row)}</small></span><span class="end">${sig(h.similarity)}${icon('arrow')}</span></button>`).join('')||hint('No eligible neighbors found.');
 }
 function connect(container,ans,hits){
  container.querySelectorAll('[data-hit]').forEach(b=>{
   const flash=()=>{highlighted=+b.dataset.hit;repaint()};const clear=()=>{highlighted=null;repaint()};
   b.onmouseenter=b.onfocus=flash;b.onmouseleave=b.onblur=clear;
   b.onclick=()=>{clear();flyHit(hits[+b.dataset.hit],ans.target).catch(fail)};
  });
  const show=container.querySelector('[data-frame-links]');if(show)show.onclick=()=>link(ans,hits,{fit:true});
 }
 function drawBlast(container,entry,{fit=true}={}){
  const {result:a,options:q={}}=entry,hits=a.hits||[],target=a.target.rev===S.m.rev;
  const gName=a.group_field_name;
  const hintText=hits.length?`${fmt(hits.length)} neighbors · ${sig(a.summary.mean_similarity)} mean cosine in ${a.space_name} (${fmt(a.dimensions)}D).`:'No eligible neighbors.';
  const tags=target&&gName?`<div class="tagRow"><button class="tag" id="otherGroup" aria-pressed="${!!q.across}">${q.across?`Include all ${esc(gName.toLowerCase())}`:`Other ${esc(gName.toLowerCase())} only`}</button></div>`:'';
  container.innerHTML=`<div class="between studyTitle"><h3>Neighbor BLAST</h3>${target&&hits.length?`<button class="tag" data-frame-links>${icon('focus')}Fit links</button>`:''}</div>
    ${hint(hintText)}${tags}
    ${!target?hint('These hits are on the parent map. Choose one to open it.'):''}
    ${a.summary.label_counts?`<details open><summary>Neighbor labels · ${a.summary.n_labels_in_hits}</summary>${distribution(a.summary.label_counts)}</details>`:''}
    ${gName&&a.summary.group_counts?`<details><summary>By ${esc(gName)} · ${a.summary.n_groups_in_hits}</summary>${distribution(a.summary.group_counts)}</details>`:''}
    <div class="between miniIntro"><span>Fly to a neighbor</span><span>Cosine</span></div>${hitsList(hits)}
    <details><summary>Method</summary>${hint(a.provenance?.method||'Cosine similarity in high-dimensional embedding space.')}${a.ms!=null?row('Search',`${Number(a.ms).toFixed(1)} ms`):''}</details>`;
  if(target){
   const across=container.querySelector('#otherGroup');
   if(across)across.onclick=()=>runOp('blast',q,{across:!q.across}).catch(fail);
  }
  connect(container,a,hits);link(a,hits,{fit});
 }
 function annotation(container,entry){
  const a=entry.result,p=a.prediction,hits=a.hits||[];
  container.innerHTML=`<div class="overline goodText">kNN label transfer · ${esc(a.label_field_name)}</div>
   <h2>${esc(pretty(p.primary_label))}</h2>
   <div class="caption">${fmt(p.n_neighbors)} cosine neighbors in ${esc(a.space_name)}</div>
   ${row('Weighted vote share',pct(p.vote_share,1))}
   ${row('Mean neighbor cosine',sig(p.mean_similarity))}
   ${a.source_labels?.types?.length?`<div class="support"><h3>Current labels in selection</h3>${a.source_labels.types.map(t=>`<div class="caption">${esc(pretty(t.label))} · ${fmt(t.count)}</div>`).join('')}</div>`:''}
   ${a.candidates?.length>1?`<h3>Other label votes</h3>${a.candidates.slice(1,5).map(x=>row(pretty(x.label),pct(x.score,1))).join('')}`:''}
   ${hits.length?`<div class="between miniIntro"><span>Evidence · fly to cell</span><span>Cosine</span></div>${hitsList(hits)}`:''}`;
  connect(container,a,hits);link(a,hits,{fit:true});
 }
 function display(entry,container=el('researchResult')){
  if(!container)return;
  const {kind,result:a}=entry;
  if(kind==='blast')drawBlast(container,entry);
  if(kind==='annotation')annotation(container,entry);
  if(kind==='labels'){
   const ag=a.agreement;
   container.innerHTML=`<h3>Cellwise label transfer</h3><div class="reading">${fmt(a.assigned)}</div>
    ${hint(`Transferred labels for ${fmt(a.assigned)} of ${fmt(a.cells)} cells using ${a.space} neighbors. Cells outside selection are dimmed.`)}
    ${ag?.comparable?row('Matches existing label',`${fmt(ag.identical)} / ${fmt(ag.comparable)} (${pct(ag.identical,ag.comparable)})`):''}
    <a class="btn full" href="/labels/${encodeURIComponent(a.token)}.csv?rev=${encodeURIComponent(S.m.rev)}" download>${icon('download')}Export labels CSV</a>
    <div class="between miniIntro"><span>Transferred label</span><span>Cells</span></div>${a.groups.map(g=>`<div class="row"><span class="labelled">${swatch(g.color)}${esc(pretty(g.label))}</span><strong>${fmt(g.n)}</strong></div>`).join('')}`;
  }
  if(container.id==='researchResult')body.scrollTop+=container.getBoundingClientRect().top-body.getBoundingClientRect().top-12;
 }
 return {display,drawBlast,link,paint,frame,distribution};
}
