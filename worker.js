/* WEAPON AI PRO — moteur de détection (Web Worker : l'interface reste fluide pendant l'analyse) */
"use strict";
var S=640, ORT_READY=false;
var session=null, engine="wasm";
function loadOrt(){
  if(ORT_READY) return;
  importScripts("./ort/ort.min.js");
  ort.env.wasm.wasmPaths=new URL("./ort/",self.location.href).href;
  ort.env.wasm.numThreads=1;
  ort.env.wasm.simd=true;
  ort.env.logLevel="error";
  ORT_READY=true;
}
function suppress(list,w,h){
 var kept=[], i, j, a, b;
 for(i=0;i<list.length;i++){
  a=list[i];
  var ox=(a.x1-a.x0)*(a.y1-a.y0); if(!(ox>0)) continue;
  var x0=Math.max(0,a.x0), y0=Math.max(0,a.y0), x1=Math.min(w,a.x1), y1=Math.min(h,a.y1);
  var vw=x1-x0, vh=y1-y0; if(vw<6||vh<6) continue;
  if((vw*vh)/ox<0.45) continue;
  var cx=(a.x0+a.x1)/2, cy=(a.y0+a.y1)/2;
  if(cx<0||cx>w||cy<0||cy>h) continue;
  var dup=false;
  for(j=0;j<kept.length;j++){
   b=kept[j];
   var iw=Math.min(a.x1,b.x1)-Math.max(a.x0,b.x0), ih=Math.min(a.y1,b.y1)-Math.max(a.y0,b.y0);
   if(iw<=0||ih<=0) continue;
   var inter=iw*ih, aa=(a.x1-a.x0)*(a.y1-a.y0), bb=(b.x1-b.x0)*(b.y1-b.y0);
   var iou=inter/(aa+bb-inter), contain=inter/Math.min(aa,bb);
   if(iou>0.45||contain>0.75){ dup=true; break; }
  }
  if(dup) continue;
  a.x0=x0; a.y0=y0; a.x1=x1; a.y1=y1;
  kept.push(a);
  if(kept.length>=60) break;
 }
 return kept;
}
function decode(scores,boxes){
 var q=scores.dims[1], out=[], i, c, cx, cy, bw, bh, s;
 for(i=0;i<q;i++){
  cx=boxes.data[i*4]; cy=boxes.data[i*4+1]; bw=boxes.data[i*4+2]; bh=boxes.data[i*4+3];
  for(c=0;c<2;c++){
   s=scores.data[i*2+c];
   if(s>=0.10) out.push({c:c,s:s,x0:(cx-bw/2)*S,y0:(cy-bh/2)*S,x1:(cx+bw/2)*S,y1:(cy+bh/2)*S});
  }
 }
 out.sort(function(a,b){return b.s-a.s;});
 out=suppress(out,S,S);
 var n=[];
 for(i=0;i<out.length;i++) n.push({c:out[i].c,s:out[i].s,x0:out[i].x0/S,y0:out[i].y0/S,x1:out[i].x1/S,y1:out[i].y1/S});
 return n;
}
self.onmessage=async function(e){
 var m=e.data||{};
 if(m.type==="init"){
  var t0=Date.now(), gpuError="", res=null, ep="wasm";
  try{
   loadOrt();
   if(session){ try{ await session.release(); }catch(err){} session=null; }
   if(m.preferGPU && self.navigator && navigator.gpu){
    try{
     var gs=await ort.InferenceSession.create(m.file,{executionProviders:["webgpu"]});
     var z=new Float32Array(3*S*S);
     await gs.run({pixel_values:new ort.Tensor("float32",z,[1,3,S,S])});
     res=gs; ep="webgpu";
    }catch(err){ gpuError=String(err&&err.message?err.message:err).slice(0,160); if(res){try{await res.release();}catch(e2){}} res=null; }
   }
   if(!res){
    res=await ort.InferenceSession.create(m.file,{executionProviders:["wasm"]});
    ep="wasm";
   }
   session=res; engine=ep;
   self.postMessage({type:"ready",ep:ep,gpuError:gpuError,loadMs:Date.now()-t0,model:m.model});
  }catch(err){
   self.postMessage({type:"ready",error:String(err&&err.message?err.message:err)});
  }
  return;
 }
 if(m.type==="detect"){
  var t1=Date.now();
  try{
   if(!session) throw new Error("modèle non chargé");
   var rgba=new Uint8ClampedArray(m.buf);
   var n=S*S, x=new Float32Array(3*n), i, j=0;
   for(i=0;i<n;i++,j+=4){ x[i]=rgba[j]/255; x[n+i]=rgba[j+1]/255; x[2*n+i]=rgba[j+2]/255; }
   var out=await session.run({pixel_values:new ort.Tensor("float32",x,[1,3,S,S])});
   var dets=decode(out.scores,out.boxes);
   self.postMessage({type:"result",id:m.id,ms:Date.now()-t1,dets:dets});
  }catch(err){
   self.postMessage({type:"result",id:m.id,error:String(err&&err.message?err.message:err)});
  }
 }
};
