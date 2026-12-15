// Fixed-size motion texture for a compact point packet. Each record reaches a
// pixel, including coincident cells; exact geometry is rendered after motion.
function motion(samples,n,z,weighted=false){
 const width=weighted?12:8,weights=weighted?new Uint32Array(samples):null;
 const src=new Uint8Array(samples),pos=new Uint16Array(samples);
 const image=new ImageData(256,256),pix=image.data;
 // Never rely on the platform’s implicit fill when an ImageData buffer is
 // composited during a pan. WebKit can turn zero-alpha pixels white.
 for(let p=3;p<pix.length;p+=4)pix[p]=255; // opaque black, neutral under screen blending
 const mag=Math.min(1,Math.max(.14,.13*(256*(1<<z)/5200)**.95));
 for(let i=0;i<n;i++){
  let j=i*width,x=pos[j/2]>>>8,y=pos[j/2+1]>>>8,at=(y*256+x)*4;
  const k=mag*src[j+7]/255*(weighted?Math.min(2,1+.1*(Math.log2(1+weights[3*i+2])-1)):1);
  pix[at]+=k*src[j+4];pix[at+1]+=k*src[j+5];pix[at+2]+=k*src[j+6];pix[at+3]=255;
  if(z>6&&x<255&&y<255){
   for(let d=4;d<=1028;d+=1024){
    pix[at+d]+=.28*k*src[j+4];pix[at+d+1]+=.28*k*src[j+5];pix[at+d+2]+=.28*k*src[j+6];pix[at+d+3]=255;
   }
  }
 }
 // Avoid clipping bright cores to featureless white in the motion preview.
 for(let j=0;j<pix.length;j+=4)if(pix[j]===255&&pix[j+1]===255&&pix[j+2]===255){pix[j]=217;pix[j+1]=238}
 return pix.buffer;
}
// One atomic response is a sequence of little-endian 12-byte headers and
// variable length bodies, in request order. It does not rely on HTTP gzip.
let epoch=-1,waiting=null;const active=new Map();
async function decompress(buf,n,width=8){
 const stream=new Blob([buf]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
 const raw=new Uint8Array(await new Response(stream).arrayBuffer());if(raw.byteLength!==n*width)throw new Error('Incomplete point payload');
 const compact=new Uint8Array(n*width);for(let j=0;j<width;j++)for(let i=0;i<n;i++)compact[i*width+j]=raw[j*n+i];
 return compact.buffer;
}
function compactBits(v){
 v&=0x55555555;v=(v|v>>>1)&0x33333333;v=(v|v>>>2)&0x0f0f0f0f;
 v=(v|v>>>4)&0x00ff00ff;return (v|v>>>8)&0xffff;
}
async function deltaPoints(bytes,n,bits,palette){
 const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
 const plain=new Uint8Array(await new Response(stream).arrayBuffer());
 const words=new Uint32Array(n*2),mul=1<<(16-bits),wide=palette.length>256;
 if(plain.length!==n*(wide?6:5))throw new Error('Incomplete density field');
 let key=0;
 for(let i=0;i<n;i++){
  key+=plain[i]|(plain[n+i]<<8)|(plain[2*n+i]<<16)|(plain[3*n+i]<<24);
  const x=compactBits(key)*mul+mul/2,y=compactBits(key>>>1)*mul+mul/2;
  const bin=plain[4*n+i]|(wide?plain[5*n+i]<<8:0);
  words[2*i]=x|(y<<16);words[2*i+1]=palette[bin];
 }
 return words.buffer;
}
async function decode(frame,palette){
 const {item,bytes,mass,size,kind,count,wire}=frame;
 let samples=null,bitmap=null,proxy=null;
 if(kind===1){
  bitmap=await createImageBitmap(new Blob([bytes],{type:'image/webp'}),{colorSpaceConversion:'none',premultiplyAlpha:'none'});
  if(bitmap.width!==size||bitmap.height!==size){bitmap.close();throw new Error('Invalid texture dimensions')}
 }else if(kind===4){
  samples=await decompress(bytes,count,12);
  const words=new Uint32Array(samples);let total=0;
  for(let i=2;i<words.length;i+=3){
   if(!words[i])throw new Error('Empty prototype');
   total+=words[i];
  }
  if(total!==mass)throw new Error('Incomplete prototype counts');
  proxy=motion(samples,count,item.z,true);
 }else if(kind===2||kind===3){
  samples=kind===2?await decompress(bytes,count):await deltaPoints(bytes,count,size/4,palette);
  proxy=motion(samples,count,item.z);
 }else if(kind!==0&&kind!==255)throw new Error('Unsupported map data');
 return {item,samples,bitmap,proxy,mass,kind,count,wire,format:kind+(size/4)*256};
}
async function batch(req,ctrl){
 const {items,have,signature,seq,ticket}=req,{palette,...wire}=req.config;
 const body=JSON.stringify({...wire,codec:6,tiles:items.map(t=>[t.z,t.x,t.y]),have});
 const response=await fetch('/tiles/batch',{method:'POST',headers:{'Content-Type':'application/json'},body,signal:ctrl.signal});
 if(!response.ok){const err=await response.json().catch(()=>null);throw new Error(err?.error||`Map request failed (${response.status})`)}
 const data=await response.arrayBuffer();if(epoch!==seq)return;
 const v=new DataView(data);let p=0;const frames=[];
 for(const item of items){
  if(p+12>data.byteLength)throw new Error('Truncated map response');
  const kind=v.getUint8(p),size=4*v.getUint8(p+1),mass=v.getUint32(p+4,true),len=v.getUint32(p+8,true);
  const count=kind===3?mass:v.getUint16(p+2,true);p+=12;
  if(p+len>data.byteLength)throw new Error('Incomplete map payload');
  frames.push({item,kind,size,count,mass,wire:len+12,bytes:new Uint8Array(data,p,len)});p+=len;
 }
 if(p!==data.byteLength)throw new Error('Unexpected data after map tiles');
 const tiles=await Promise.all(frames.map(f=>decode(f,palette)));
 if(epoch!==seq){for(const t of tiles)t.bitmap?.close?.();return}
 // Switch the whole set in one frame, even when only a few tiles changed.
 const transfers=[];for(const t of tiles)for(const v of [t.samples,t.bitmap,t.proxy])if(v)transfers.push(v);
 postMessage({tiles,have,signature,seq,ticket,wire:data.byteLength},transfers);
}
function pump(){
 if(!waiting||active.size>=3)return;
 const req=waiting;waiting=null;
 const ctrl=new AbortController();active.set(ctrl,req);
 batch(req,ctrl).catch(e=>{
  if(e.name!=='AbortError'&&req.seq===epoch)postMessage({seq:req.seq,ticket:req.ticket,error:e.message});
 }).finally(()=>{active.delete(ctrl);pump()});
}
onmessage=e=>{
 const req=e.data;
 if(req.seq!==epoch){epoch=req.seq;for(const ctrl of active.keys())ctrl.abort();active.clear()}
 waiting=req;pump();
};
