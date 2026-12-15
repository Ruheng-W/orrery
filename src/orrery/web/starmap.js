/* Quantized world positions never become a JS object per cell.
 * Tile bytes are consumed directly by the GPU or a CPU raster, then released.
 */
const VERT=`#version 300 es
precision highp float;
layout(location=0) in vec2 pos;
layout(location=1) in vec4 rgba;
layout(location=2) in float weight;

uniform vec2 viewport;
uniform vec3 tile;
uniform vec4 params; // dpr, spacing in CSS pixels, point radius, layer opacity
out vec3 tint;
out float strength;
out float point;
void main(){
 vec2 clip=(pos*tile.z+tile.xy)/viewport;
 gl_Position=vec4(clip.x*2.-1.,1.-clip.y*2.,0.,1.);
 float energy=log2(1.+max(weight,1.));
 point=clamp(params.z*(2.15+.07*energy),2.0,18.0);
 float factor=clamp(.075+.047*energy+.0085*energy*energy,.125,2.1);
 float cell=smoothstep(1.28,3.8,params.z);
 strength=mix(factor,.95,cell)*rgba.a*params.w;
 tint=mix(pow(rgba.rgb,vec3(1.36)),vec3(1),clamp(.018*energy-.08,0.,.28));
 gl_PointSize=point*params.x;
}`;
const FRAG=`#version 300 es
precision highp float;
in vec3 tint;
in float strength;
in float point;
out vec4 color;
void main(){
 vec2 p=2.*gl_PointCoord-1.;float q=dot(p,p);
 float core=exp2(-mix(6.,10.,smoothstep(3.,8.,point))*q);float halo=exp2(-3.8*q);
 float alpha=(.85*core+.15*halo)*(1.-smoothstep(.65,1.,q));
 color=vec4(tint*strength*alpha,1.);
}`;
const FULL=`#version 300 es
out vec2 uv;
void main(){uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(uv*2.-1.,0.,1.);}`;
const BLUR=`#version 300 es
precision highp float;
uniform sampler2D source;
uniform vec2 stepUV;
in vec2 uv;
out vec4 color;
void main(){
 vec3 c=texture(source,uv).rgb*.227027;
 vec2 s=stepUV*1.384615,t=stepUV*3.230769;
 c+=(texture(source,uv-s).rgb+texture(source,uv+s).rgb)*.316216;
 c+=(texture(source,uv-t).rgb+texture(source,uv+t).rgb)*.070270;
 color=vec4(c,1.);
}`;
const LIGHT=`#version 300 es
precision highp float;
uniform sampler2D field;
uniform sampler2D glow;
in vec2 uv;
out vec4 color;
void main(){
 vec3 stars=texture(field,uv).rgb+texture(glow,uv).rgb*.68;
 float lum=max(max(stars.r,stars.g),stars.b);
 float power=1.18*(1.-exp(-1.52*lum));
 vec3 hue=stars/max(.0001,lum);
 float highlight=max(0.,lum-.92);
 vec3 result=power*hue+vec3(highlight/(1.+highlight))*.22;
 color=vec4(result,1.);
}`;
function program(gl,vs,fs){
  const p=gl.createProgram();
  for(const [type,src] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
    let s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p,s);gl.deleteShader(s);
  }
  gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(p));
  return p;
}
const QUAD=`#version 300 es
precision highp float;
uniform vec2 viewport;
uniform vec3 tile;
out vec2 uv;
void main(){
 uv=vec2(gl_VertexID&1,gl_VertexID>>1);
 vec2 p=(tile.xy+uv*tile.z)/viewport;
 gl_Position=vec4(2.*p.x-1.,1.-2.*p.y,0.,1.);
}`;
const DENSITY=`#version 300 es
precision highp float;
uniform sampler2D sky;
uniform float exposure;
in vec2 uv;
out vec4 color;
void main(){
 vec3 rgb=texture(sky,uv).rgb;
 float m=max(rgb.r,max(rgb.g,rgb.b));
 // Keep the compressed WebP black point black. Recover highlight energy into
 // one common framebuffer so glow crosses the quadrant boundaries naturally.
 vec3 c=max(vec3(0.),rgb-.006);
 // The linear projections place hundreds of cells in a screen pixel. Do not
 // let the blue, pink and cyan channels all flatten to display white.
 vec3 c0=c*(1.32+.15*m);
 float peak=max(.00001,max(c.r,max(c.g,c.b)));
 vec3 curve=c/peak * (.535*pow(min(1.,peak/.639),3.25)+.09*peak);
 color=vec4(mix(c0,curve,exposure),1.);
}`;
// Contiguous chunks of a Morton-ordered packet have small bounding boxes.
// Discard only chunks entirely outside the viewport plus the sprite radius.
// Unlike a sample, this preserves all visible cells even along tile edges.
function makeRanges(bytes,n,stride){
 if(n<3072)return null;
 const h=new Uint16Array(bytes),ranges=new Uint16Array(Math.ceil(n/256)*4);
 for(let start=0,at=0;start<n;start+=256,at+=4){
  let x0=65535,y0=65535,x1=0,y1=0;
  for(let i=start*stride,end=Math.min(n,start+256)*stride;i<end;i+=stride){
   const x=h[i],y=h[i+1];if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y;
  }
  ranges[at]=x0;ranges[at+1]=y0;ranges[at+2]=x1;ranges[at+3]=y1;
 }
 return ranges;
}
class GLView{
  constructor(gl){
    this.gl=gl;
    // Accumulate overlapping stars without saturating each color separately.
    // WebGL 2 permits blending into 16F when renderable floating color exists.
    this.hdr=!!gl.getExtension('EXT_color_buffer_float');this.density=program(gl,QUAD,DENSITY);this.quadTile=gl.getUniformLocation(this.density,'tile');this.quadViewport=gl.getUniformLocation(this.density,'viewport');this.exposure=gl.getUniformLocation(this.density,'exposure');
    this.stars=program(gl,VERT,FRAG);this.light=program(gl,FULL,LIGHT);this.blur=program(gl,FULL,BLUR); this.small=[];
    this.params=Object.fromEntries(['viewport','tile','params'].map(k=>[k,gl.getUniformLocation(this.stars,k)]));
    this.tex=gl.createTexture();this.fb=gl.createFramebuffer();
    gl.bindTexture(gl.TEXTURE_2D,this.tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER,gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER,gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
    gl.bindFramebuffer(gl.FRAMEBUFFER,this.fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,this.tex,0);
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  }
  add(t,samples){
    // Keep an accurate CPU byte count until this tile is *actually* drawn.
    // A high-velocity zoom can cross six levels without ever resting on one.
    if(samples){t.samples=samples;t.cost+=samples.byteLength}
  }
  prepare(t){
    if(t.buf||t.texture||!t.count)return;
    const gl=this.gl,samples=t.samples;
    if(samples){
      t.ranges=makeRanges(samples,t.count,t.kind===4?6:4);t.cost+=t.ranges?.byteLength||0;
      t.buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,t.buf);
      gl.bufferData(gl.ARRAY_BUFFER,samples,gl.STATIC_DRAW);t.samples=null;
    }else if(t.surface){
      t.texture=gl.createTexture();gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,t.texture);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,t.surface);
      t.cost+=t.surface.width*t.surface.height*4;
    }
  }
  remove(t){if(t.buf)this.gl.deleteBuffer(t.buf);if(t.texture)this.gl.deleteTexture(t.texture);t.surface?.close?.()}
  draw(w,h,dpr,items){
    // Upload only visible tiles. Motion always uses the exact built-in proxy.
    for(const [t] of items)this.prepare(t);
    const gl=this.gl,W=gl.canvas.width,H=gl.canvas.height;
    // Only formerly overfull point tiles can introduce highlight clipping
    // in this path; keep ordinary views at their original memory footprint.
    const wide=this.hdr&&items.some(([tile])=>tile.kind===3&&tile.count>56000);
    if(W!==this.w||H!==this.h||wide!==this.wide){
      this.wide=wide;
      this.w=W;this.h=H;gl.bindTexture(gl.TEXTURE_2D,this.tex);
      gl.texImage2D(gl.TEXTURE_2D,0,wide?gl.RGBA16F:gl.RGBA8,W,H,0,gl.RGBA,wide?gl.HALF_FLOAT:gl.UNSIGNED_BYTE,null);
      this.sw=Math.ceil(W/8);this.sh=Math.ceil(H/8);
      for(let i=0;i<2;i++){
        const pair=this.small[i]??={tex:gl.createTexture(),fb:gl.createFramebuffer()};
        gl.bindTexture(gl.TEXTURE_2D,pair.tex);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,this.sw,this.sh,0,gl.RGBA,gl.UNSIGNED_BYTE,null);
        gl.bindFramebuffer(gl.FRAMEBUFFER,pair.fb);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,pair.tex,0);
      }
    }
    gl.bindTexture(gl.TEXTURE_2D,null);gl.bindFramebuffer(gl.FRAMEBUFFER,this.fb);
    gl.viewport(0,0,W,H);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);
    this.vertices=0;gl.disable(gl.BLEND);gl.useProgram(this.density);gl.activeTexture(gl.TEXTURE0);
    gl.uniform2f(this.quadViewport,w,h);gl.uniform1f(this.exposure,this.adapt||0);
    for(const [t,x,y,size] of items){
      if(!t.texture)continue;
      gl.bindTexture(gl.TEXTURE_2D,t.texture);gl.uniform3f(this.quadTile,x,y,size);
      gl.drawArrays(gl.TRIANGLE_STRIP,0,4);this.vertices+=4;
    }
    gl.useProgram(this.stars);gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE);
    gl.uniform2f(this.params.viewport,w,h);gl.enableVertexAttribArray(0);gl.enableVertexAttribArray(1);
    for(const [t,x,y,size,r,alpha] of items){
      if(!t.buf||!t.count)continue;
      gl.uniform3f(this.params.tile,x,y,size);
      gl.uniform4f(this.params.params,dpr,size/256,r,alpha);
      gl.bindBuffer(gl.ARRAY_BUFFER,t.buf);
      const stride=t.kind===4?12:8;
      gl.vertexAttribPointer(0,2,gl.UNSIGNED_SHORT,true,stride,0);
      gl.vertexAttribPointer(1,4,gl.UNSIGNED_BYTE,true,stride,4);
      if(t.kind===4){
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2,1,gl.UNSIGNED_INT,false,stride,8);
      }else gl.disableVertexAttribArray(2);
      if(!t.ranges){gl.drawArrays(gl.POINTS,0,t.count);this.vertices+=t.count;continue}
      const table=t.ranges,pad=12,s=65535/size;
      const x0=(-x-pad)*s,y0=(-y-pad)*s,x1=(w+pad-x)*s,y1=(h+pad-y)*s;
      let start=-1;
      for(let i=0;i<table.length;i+=4){
       const draw=table[i]<=x1&&table[i+2]>=x0&&table[i+1]<=y1&&table[i+3]>=y0;
       if(draw){if(start<0)start=i*64;continue}
       if(start>=0){gl.drawArrays(gl.POINTS,start,i*64-start);this.vertices+=i*64-start;start=-1}
      }
      if(start>=0){gl.drawArrays(gl.POINTS,start,t.count-start);this.vertices+=t.count-start}
    }
    gl.disableVertexAttribArray(0);gl.disableVertexAttribArray(1);gl.disableVertexAttribArray(2);
    gl.disable(gl.BLEND);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,this.small[0].fb);
    gl.blitFramebuffer(0,0,W,H,0,0,this.sw,this.sh,gl.COLOR_BUFFER_BIT,gl.LINEAR);
    gl.viewport(0,0,this.sw,this.sh);gl.useProgram(this.blur);
    for(let i=0;i<2;i++){
      gl.bindFramebuffer(gl.FRAMEBUFFER,this.small[1-i].fb);
      gl.bindTexture(gl.TEXTURE_2D,this.small[i].tex);
      gl.uniform2f(gl.getUniformLocation(this.blur,'stepUV'),i?0:1/this.sw,i?1/this.sh:0);
      gl.drawArrays(gl.TRIANGLES,0,3);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,W,H);gl.useProgram(this.light);
    gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,this.small[0].tex);
    gl.uniform1i(gl.getUniformLocation(this.light,'glow'),1);
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,this.tex);gl.drawArrays(gl.TRIANGLES,0,3);
  }
}
// A CPU rescue path for browsers with hardware rendering disabled. All records
// contribute to a 2x tile. Deep tiles keep their raw positions for sharp stars.
class CPUView{
  constructor(cv){this.ctx=cv.getContext('2d',{alpha:false})}
  add(t,samples){
    if(samples){t.raw={h:new Uint16Array(samples),b:new Uint8Array(samples),weights:t.kind===4?new Uint32Array(samples):null};t.cost+=samples.byteLength}
    else t.raster=t.surface;
  }
  remove(t){t.surface?.close?.()}
  draw(w,h,dpr,items){
    const c=this.ctx;c.setTransform(dpr,0,0,dpr,0,0);c.globalCompositeOperation='source-over';c.globalAlpha=1;
    c.fillStyle='black';c.fillRect(0,0,w,h);c.globalCompositeOperation='lighter';
    for(const [t,x,y,s,r,alpha] of items){
      if(!t.count)continue;c.globalAlpha=alpha;
      if(t.raster){c.drawImage(t.raster,x,y,s+.13,s+.13);continue}
      let {h,b,weights}=t.raw;
      for(let i=0;i<t.count;i++){
        let j=i*(weights?12:8),px=x+h[j/2]*s/65536,py=y+h[j/2+1]*s/65536;
        const energy=weights?Math.log2(1+weights[3*i+2]):1;
        const radius=r*.72*(1+.03*(energy-1)),red=b[j+4],green=b[j+5],blue=b[j+6];
        c.fillStyle=`rgba(${red},${green},${blue},${b[j+7]/255*Math.min(1,.38+.12*energy+r*.07)})`;
        c.beginPath();c.arc(px,py,radius,0,6.29);c.fill();
      }
    }
  }
}
// The compositor moves whole tile surfaces while the camera is moving. This
// decouples a wheel frame from WebGL driver fences and from network latency.
// On settling, draw the original vertex buffers with an eighth-res glow pass.
export class StarMap{
 constructor(canvas,draw,onError){
  this.canvas=canvas;this.dirty=draw;this.onError=onError;this.tiles=new Map();this.bytes=0;this.used=0;this.seq=0;
  const gl=canvas.getContext('webgl2',{alpha:false,antialias:false,depth:false,stencil:false,preserveDrawingBuffer:false});
  this.backend=gl?new GLView(gl):new CPUView(canvas);this.device=gl?'WebGL 2':'Canvas 2D';
  canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();this.onError('Graphics memory was reclaimed. Reload this view to continue.')});
  this.worker=new Worker('/web/packets.js?v=1');this.worker.onmessage=e=>this.receive(e.data);
  this.worker.onerror=()=>this.onError('The streaming worker could not start. Reload this view to reconnect.');
  this.limit=36*1024*1024;this.lod=0;this.fetched=0;this.groups=new Map();this.ticket=0;
  this.plane=document.createElement('canvas');this.plane.id='motionTiles';canvas.before(this.plane);
  this.motionCtx=this.plane.getContext('2d',{willReadFrequently:true});this.density=1;
  this.moving=false;this.ready=false;this.stopTimer=0;this.lastDraw='';
 }
 set(m,by,filters,layer=''){
  this.m=m;this.by=by;this.filters=filters;this.layer=layer;
  const query=new URLSearchParams();if(Object.keys(filters).length)query.set('filters',JSON.stringify(filters));if(layer)query.set('layer',layer);
  this.suffix=query.size?'?'+query:'';this.base=`/tiles/${m.id}/${m.rev}/${by}/`;
  const sig=this.base+this.suffix;if(this.sig===sig)return;
  const palette=(m.fields[by]?.colors||[]).map(s=>{let v=parseInt(s.slice(1),16);return 0xff000000|v>>16|(v&0xff00)|(v&255)<<16});
  this.config={atlas:m.id,rev:m.rev,by,filters,layer,palette};this.sig=sig;this.seq++;this.req='';this.target=null;this.lastDraw='';this.ready=false;
  for(const [,t] of this.tiles)this.backend.remove(t);
  this.tiles.clear();this.groups.clear();this.primed=false;this.focus=null;this.plane.replaceChildren();this.bytes=0;
  this.canvas.style.opacity=0;this.plane.style.opacity=1;this.dirty();
 }
 receive(msg){
  if(msg.error){if(msg.seq===this.seq&&msg.ticket===this.ticket){this.req='';this.onError(msg.error)}return}
  const {tiles,have,signature,ticket,seq}=msg;
  if(seq!==this.seq){for(const t of tiles)t.bitmap?.close?.();return}
  this.fetched+=msg.wire;
  // A changed rectangle may finish before its predecessor. Its cached
  // neighbors cannot be replaced by tiles chosen for the older rectangle.
  const current=ticket===this.ticket;
  if(tiles.some((t,i)=>t.kind===255&&this.tiles.get(t.item.key)?.format!==have[i])){
   for(const t of tiles)t.bitmap?.close?.();
   if(current){this.req='';this.dirty()}
   return;
  }
  for(const {item,samples,bitmap,proxy,kind,mass,count,wire,format} of tiles){
   const key=item.key,old=this.tiles.get(key);
   if(kind===255)continue;
   if(old){
    if(!current||old.format===format){bitmap?.close?.();continue}
    this.backend.remove(old);this.bytes-=old.cost;this.lastDraw='';
   }
   let tile={...item,count:kind>=2?count:mass?4:0,kind,mass,wire,format,surface:bitmap,
    cost:bitmap?bitmap.width*bitmap.height*4:0,time:performance.now()};
   if(proxy){
    const surface=document.createElement('canvas');surface.width=surface.height=256;
    surface.getContext('2d',{willReadFrequently:true}).putImageData(new ImageData(new Uint8ClampedArray(proxy),256,256),0,0);
    tile.surface=surface;tile.cost+=proxy.byteLength;
   }
   if(tile.count)this.backend.add(tile,samples);
   this.tiles.set(key,tile);this.bytes+=tile.cost;
  }
  if(current){
   this.groups.set(signature,tiles.map(t=>[t.item.key,this.tiles.get(t.item.key).format]));
   if(this.groups.size>48)this.groups.delete(this.groups.keys().next().value);
  }
  this.dirty();
 }
 // Sorting the key, not the render order, keeps the set stable when the
 // nearest tile changes during a drag. A warm pan sends only new detail.
 group(items){return items.map(t=>t.key).sort().join(',')}
 complete(sig){
  const g=this.groups.get(sig);return g&&g.every(([key,f])=>this.tiles.get(key)?.format===f);
 }
 request(items,prime=false){
  if(!items.length)return;
  const signature=this.group(items);
  if(!prime){
   if(this.req===signature)return;
   this.req=signature;this.ticket++;
   if(this.complete(signature))return;
  }
  const have=items.map(t=>this.tiles.get(t.key)?.format??-1);
  this.worker.postMessage({items,have,signature,config:this.config,seq:this.seq,ticket:prime?-1:this.ticket});
 }
 ref(z,x,y){return {key:`${this.seq}:${z}/${x}/${y}`,z,x,y,seq:this.seq}}
 visible(z,cam,w,h){
  let n=1<<z,sw=w/(2*cam.s),sh=h/(2*cam.s),tiles=[];
  let x0=Math.max(0,Math.floor((cam.x-sw)*n)),x1=Math.min(n-1,Math.floor((cam.x+sw)*n));
  let y0=Math.max(0,Math.floor((cam.y-sh)*n)),y1=Math.min(n-1,Math.floor((cam.y+sh)*n));
  for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
   const t=this.ref(z,x,y);t.d=(x+.5-cam.x*n)**2+(y+.5-cam.y*n)**2;tiles.push(t);
  }
  return tiles.sort((a,b)=>a.d-b.d);
 }
 layout(need,cam,w,h,protect,guided=false){
  // Display the best available detail on top of a single complete preview.
  // A guided flight preloads the destination, not the rectangles it crosses;
  // a pan may already have all but one strip of the newly visible tiles.
  let front,back;
  for(let z=need[0]?.z??-1;z>=0;z--){
   const refs=z===need[0].z?need:this.visible(z,cam,w,h);
   const tiles=refs.map(t=>this.tiles.get(t.key));
   // Never mix point and image exposure. The point encodings share a proxy;
   // empty tiles are black in both. Give the nearest nonempty tile priority.
   const format=t=>t.kind===1?t.format:2;
   const first=tiles.find(t=>t?.mass);
   const cover=tiles.filter(t=>t&&(!t.mass||format(t)===format(first)));
   if(!cover.length)continue;
   const missing=cover.length<refs.length;
   // The final packet of a guided flight can be tiny relative to the
   // intervening field. Reveal that level only as a complete rectangle.
   if(missing&&(guided||front))continue;
   for(const t of cover)protect.add(t.key);
   const size=cam.s/(1<<z),left=w*.5-cam.x*cam.s,top=h*.5-cam.y*cam.s;
   const group={refs,cover,missing,size,left,top};
   if(front){back=group;break}
   front=group;
   const now=performance.now();
   if(guided&&this.guideLevel!==z){this.guideLevel=z;this.guideSince=now}
   const arrived=Math.min(...cover.map(t=>t.time));
   // A prefetched destination can be older than its first complete view.
   const revealed=guided?Math.max(arrived,this.guideSince):arrived;
   front.alpha=this.moving?Math.min(1,(now-revealed)/75):1;
   if(!missing&&front.alpha===1)break;
  }
  const plane=this.plane,density=this.density||1;
  const scale=Math.min(1,Math.sqrt(960000/(w*h)))*density;
  const W=Math.round(w*scale),H=Math.round(h*scale);
  if(plane.width!==W||plane.height!==H){plane.width=W;plane.height=H}
  const c=this.motionCtx;c.setTransform(W/w,0,0,H/h,0,0);c.globalAlpha=1;
  c.fillStyle='#000000';c.fillRect(0,0,w,h);this.used=0;
  const paint=(ctx,{cover,size,left,top})=>{
   // A magnified tile's outer pixel would otherwise be clamped and
   // repeated even if the next texel is available on its neighbor.
   // Stitch the texture before filtering it up to the displayed size.
   const edge=cover.find(t=>t.surface)?.surface.width;
   if(guided&&cover.length>1&&edge&&size*scale>edge&&cover.every(t=>!t.surface||t.surface.width===edge)){
    const xs=cover.map(t=>t.x),ys=cover.map(t=>t.y),x0=Math.min(...xs),y0=Math.min(...ys);
    const nx=Math.max(...xs)+1-x0,ny=Math.max(...ys)+1-y0;
    const source=this.mosaic??=document.createElement('canvas');
    const key=this.group(cover)+':'+edge;
    if(key!==this.stitched){
     source.width=nx*edge;source.height=ny*edge;
     const m=source.getContext('2d',{willReadFrequently:true});
     for(const t of cover){
      const x=(t.x-x0)*edge,y=(t.y-y0)*edge;
      if(t.surface)m.drawImage(t.surface,x,y);else m.fillRect(x,y,edge,edge);
     }
     this.stitched=key;
    }
    for(const t of cover)this.used+=t.count;
    ctx.drawImage(source,left+x0*size,top+y0*size,nx*size,ny*size);return;
   }
   for(const t of cover){
    const x=left+t.x*size,y=top+t.y*size,side=size+.6/scale;
    if(t.surface)ctx.drawImage(t.surface,x,y,side,side);
    else ctx.fillRect(x,y,side,side);
    this.used+=t.count;
   }
  };
  if(back)paint(c,back);
  if(!front)return;
  c.globalAlpha=back?front.alpha:1;
  if(!front.missing){paint(c,front);return}
  // Fade only the exposed edges, not the whole view. A tiny occupancy mask
  // is expanded with bilinear filtering to feather edges and corners alike.
  const {refs,cover,size,left,top}=front;
  const tmp=this.detail??=document.createElement('canvas');
  if(tmp.width!==W||tmp.height!==H){tmp.width=W;tmp.height=H}
  const d=tmp.getContext('2d',{willReadFrequently:true});d.setTransform(W/w,0,0,H/h,0,0);
  d.clearRect(0,0,w,h);paint(d,front);
  const mask=this.fringe??=document.createElement('canvas'),step=10;
  const xs=refs.map(t=>t.x),ys=refs.map(t=>t.y),x0=Math.min(...xs),y0=Math.min(...ys);
  mask.width=(Math.max(...xs)-x0+1)*step;mask.height=(Math.max(...ys)-y0+1)*step;
  const g=mask.getContext('2d',{willReadFrequently:true});
  for(const t of refs)if(!cover.includes(this.tiles.get(t.key)))
   g.fillRect((t.x-x0)*step-1,(t.y-y0)*step-1,step+2,step+2);
  d.globalCompositeOperation='destination-out';
  d.drawImage(mask,left+x0*size,top+y0*size,mask.width*size/step,mask.height*size/step);
  d.globalCompositeOperation='source-over';c.drawImage(tmp,0,0,w,h);
 }
 preview(need,cam,w,h,protect,guided){
  this.layout(need,cam,w,h,protect,guided);
  // Precompose the opaque preview against the same sky. Painting a full
  // screen blend behind every moving label can stall the window compositor.
  const plane=this.plane,ctx=this.motionCtx;
  if(!this.moving||this.canvas.parentElement.classList.contains('is-projected')){plane.style.mixBlendMode='';return}
  if(!plane.style.mixBlendMode)plane.style.mixBlendMode='normal';
  const W=plane.width,H=plane.height;
  if(!this.sky||this.sky.width!==W||this.sky.height!==H){
   const bg=this.sky=document.createElement('canvas');bg.width=W;bg.height=H;
   const c=bg.getContext('2d',{willReadFrequently:true,alpha:false});
   c.setTransform(.61*W,0,0,.70*H,.49*W,.43*H);
   const g=c.createRadialGradient(0,0,0,0,0,1);
   g.addColorStop(0,'#0b1127');g.addColorStop(.5,'#060b19');g.addColorStop(1,'#03060e');
   c.fillStyle=g;c.fillRect(-2,-2,4,4);
  }
  ctx.save();ctx.setTransform(1,0,0,1,0,0);ctx.globalAlpha=1;
  ctx.globalCompositeOperation='screen';ctx.drawImage(this.sky,0,0);ctx.restore();
 }
 draw(cam,w,h,dpr,moving,now,aim){
  if(!this.m||!w||!h)return;
  const desired=Math.log2(cam.s/528);let z=this.target??Math.round(desired);
  if(desired>z+.6||desired<z-.6)z=Math.round(desired);
  z=Math.max(0,Math.min(14,z));
  let need=this.visible(z,cam,w,h);
  while(z>0&&need.length>12)need=this.visible(--z,cam,w,h);
  this.target=z;const root=this.ref(0,0,0),protect=new Set([root.key]);
  this.visibleTiles=need.length;
  // The transport follows the destination, not every intermediate position
  // of the spring. Never let a transient bounding rectangle choose the final
  // quality of a known guided-flight view.
  let reqs=need;
  if(aim){
   let level=Math.max(0,Math.min(14,Math.round(Math.log2(aim.s/528))));
   reqs=this.visible(level,aim,w,h);while(level>0&&reqs.length>12)reqs=this.visible(--level,aim,w,h);
   if(!moving)reqs=need;
  }
  const focusKeys=new Set(reqs.map(t=>t.key));
  for(const k of focusKeys)protect.add(k);
  if(need.length&&z&&!this.primed&&!this.tiles.has(root.key)){
   this.primed=true;this.request([root],true);
  }
  for(const t of need)protect.add(t.key);
  // A wheel gesture usually traverses a series of shrinking rectangles
  // within one level. Already queued cells need no second network trip.
  // When the camera comes to rest, always verify the precise visible set.
  if(!(moving&&aim&&this.focus&&reqs.every(t=>this.focus.has(t.key)))){
   this.focus=focusKeys;this.request(reqs);
  }
  // On a large guided zoom, prioritize the destination and fetch one
  // real intermediate field. Direct flights otherwise enlarge the root
  // image by two orders of magnitude until their last camera frame.
  if(aim?.fixed&&aim.start!==this.lastFlight&&this.complete(this.group(reqs))){
   this.lastFlight=aim.start;
   const goal=reqs[0]?.z,origin=Math.max(0,Math.round(Math.log2(aim.start.s/528)));
   if(goal-origin>2){
    const mid=Math.round((goal+origin)/2);
    const focus=this.visible(mid,{x:aim.x,y:aim.y,s:Math.min(w,h)*(1<<mid)},w,h);
    if(focus.length&&focus.length<=12&&focus.some(t=>!this.tiles.has(t.key)))this.request(focus,true);
   }
  }
  this.pending=need.filter(t=>!this.tiles.has(t.key)).length;
  if(!this.pending&&need.length&&!this.complete(this.group(need)))this.pending=1;
  this.visibleBytes=need.reduce((s,t)=>s+(this.tiles.get(t.key)?.wire||0),0);
  if(moving){
   clearTimeout(this.stopTimer);this.stopTimer=0;this.ready=false;
   this.canvas.style.transition='none';this.canvas.style.opacity=0;this.plane.style.transition='none';this.plane.style.opacity=1;
  }
  // Wait through a single-frame reversal before submitting a new full-size
  // WebGL pass. The compositor still follows the camera on every frame.
  if(this.moving&&!moving){this.stopTimer=setTimeout(()=>{this.stopTimer=0;this.dirty()},32)}
  if(moving && !this.moving){this.slow=0;this.tFrame=now}
  if(moving){const dt=now-this.tFrame;this.tFrame=now;
    if(dt>23&&++this.slow===3&&this.density>.6){this.density*=.76;this.slow=0}
  }
  this.moving=moving;this.lod=z;
  if(!aim?.fixed)this.guideLevel=null;
  if(moving||this.pending||this.stopTimer||!need.length){this.preview(need,cam,w,h,protect,aim?.fixed)}
  else{
   const hash=this.seq+':'+[cam.x,cam.y,cam.s,w,h,dpr,z].join(',');
   if(hash!==this.lastDraw){
    const W=Math.round(w*dpr),H=Math.round(h*dpr);
    if(this.canvas.width!==W||this.canvas.height!==H){this.canvas.width=W;this.canvas.height=H}
    let items=[];this.used=0;
    for(const n of need){
     const t=this.tiles.get(n.key),s=cam.s/(1<<t.z),x=w*.5+(t.x/(1<<t.z)-cam.x)*cam.s,y=h*.5+(t.y/(1<<t.z)-cam.y)*cam.s;
     // Sparse portals must resolve real points even at fit-to-window zoom.
     const sparse=4.8*Math.pow(1+this.m.rows/2400,-.31);
     const r=Math.max(.92,sparse,Math.min(2,s/256*1.12),Math.min(4.8,1.04*(cam.s/4900)**.39));
     this.used+=t.count;items.push([t,x,y,s,r,1]);
    }
    const pc=this.m.kind==='cells'&&!this.m.source&&this.m.rows>5000000&&!Object.keys(this.filters).length;
    this.backend.adapt=pc?Math.max(0,Math.min(1,Math.log2(this.m.rows/(256*(1<<z))**2)/5)):0;
    const t0=performance.now();this.backend.draw(w,h,dpr,items);this.bytes=0;for(const t of this.tiles.values())this.bytes+=t.cost;this.drawMs=performance.now()-t0;if(this.device==='WebGL 2')this.used=this.backend.vertices;this.lastDraw=hash;
   }
   if(!this.ready){
    this.ready=true;this.preview(need,cam,w,h,protect);this.canvas.style.transition='opacity .07s';this.canvas.style.opacity=1;
    this.plane.style.transition='opacity .07s';this.plane.style.opacity=0;
   }
  }
  for(const key of protect)if(this.tiles.has(key)){let item=this.tiles.get(key);this.tiles.delete(key);this.tiles.set(key,item)}
  for(const [key,t] of this.tiles){
    if(this.bytes<=this.limit&&this.tiles.size<=200)break;
    if(protect.has(key))continue;
    this.tiles.delete(key);this.bytes-=t.cost;this.backend.remove(t);

  }
 }
}
