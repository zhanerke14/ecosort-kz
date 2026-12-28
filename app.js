import * as ort from './ort.wasm.min.mjs';

const $=id=>document.getElementById(id);
const LABELS={glass:'Шыны',metal:'Металл',paper:'Қағаз',plastic:'Пластик'};
const ICONS={glass:'🍾',metal:'🥫',paper:'📄',plastic:'🧴'};
const TIPS={
 glass:'Бөтелке немесе банканы босатып, шыныға арналған контейнерге салыңыз. Сынған шыныны қолмен ұстамаңыз.',
 metal:'Металл қаптаманы босатып, металға арналған қабылдау жәшігіне салыңыз.',
 paper:'Құрғақ әрі таза қағаз бен картонды қағазға арналған контейнерге салыңыз.',
 plastic:'Пластик қаптаманы босатып, қайта өңдеу белгісін тексеріңіз. Жергілікті қабылдау ережесін сақтаңыз.'
};
let readyPromise=null, session=null, config=null, currentURL=null, version=0;
let cameraStream=null,cameraRequest=0;
const CACHE_NAME='ecosort-gh-v2';
ort.env.wasm.numThreads=1;
ort.env.wasm.proxy=false;
ort.env.wasm.wasmPaths=new URL('./',import.meta.url).href;
function status(text,type=''){
 const n=$('modelStatus');n.className='status '+type;
 n.replaceChildren(Object.assign(document.createElement('span'),{className:'dot'}),document.createTextNode(' '+text));
}
function back(text,error=false){const f=$('feedback');f.hidden=!text;f.textContent=text;f.className='feedback'+(error?' error':'');}
function loadModel(){
 if(readyPromise)return readyPromise;
 $('retryBtn').hidden=true;status('Модель жүктелуде…');
 readyPromise=(async()=>{
  const res=await fetch('./model-config.json');if(!res.ok)throw new Error('Model configuration unavailable');
  config=await res.json();
  if(config.architecture!=='mobilenet_v2'||config.classes.join(',')!=='glass,metal,paper,plastic')throw new Error('Unexpected model configuration');
  session=await ort.InferenceSession.create(new URL('./model.onnx',import.meta.url).href,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
  status('Модель дайын','ready');
  return session;
 })().catch(e=>{readyPromise=null;session=null;status('Модель жүктелмеді','fail');$('retryBtn').hidden=false;console.error(e);throw e;});
 return readyPromise;
}
function reset(){
 stopCamera();
 version++;if(currentURL){URL.revokeObjectURL(currentURL);currentURL=null;}
 $('photo').hidden=true;$('photo').removeAttribute('src');$('empty').hidden=false;$('resetBtn').hidden=true;
 $('result').hidden=true;back('');$('camera').value='';$('gallery').value='';
}
function decode(blob){return new Promise((resolve,reject)=>{
 const img=new Image(),url=URL.createObjectURL(blob);
 img.onload=()=>resolve({img,url});img.onerror=()=>{URL.revokeObjectURL(url);reject(new Error('Image decoding failed'));};
 img.src=url;
});}
function preprocess(img,cfg){
 const [w,h]=[img.naturalWidth,img.naturalHeight];if(!w||!h)throw new Error('Invalid image size');
 const resize=cfg.resize_short_side,size=cfg.input_size;
 const nw=w<h?resize:Math.floor(w*resize/h);
 const nh=h<w?resize:Math.floor(h*resize/w);
 // Match torchvision: shorter side 256, center crop 224, then ImageNet normalization.
 // Crop in source space for extreme aspect ratios to avoid large temporary allocations.
 const cropX=Math.round((nw-size)/2),cropY=Math.round((nh-size)/2);
 const c=document.createElement('canvas');c.width=size;c.height=size;
 const ctx=c.getContext('2d',{willReadFrequently:true});
 ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality='high';ctx.fillStyle='#000';ctx.fillRect(0,0,size,size);
 ctx.drawImage(img,cropX*w/nw,cropY*h/nh,size*w/nw,size*h/nh,0,0,size,size);
 const rgba=ctx.getImageData(0,0,size,size).data,area=size*size,t=new Float32Array(3*area);
 for(let i=0;i<area;i++)for(let ch=0;ch<3;ch++)t[ch*area+i]=(rgba[4*i+ch]/255-cfg.mean[ch])/cfg.std[ch];
 return new ort.Tensor('float32',t,[1,3,size,size]);
}
function softmax(values){const vmax=Math.max(...values),exp=values.map(x=>Math.exp(x-vmax)),sum=exp.reduce((a,b)=>a+b,0);return exp.map(x=>x/sum);}
const pct=v=>(100*v).toFixed(1).replace('.',',')+'%';
function render(prob){
 const rank=prob.map((p,i)=>({p,key:config.classes[i]})).sort((a,b)=>b.p-a.p),top=rank[0],accepted=top.p>=config.threshold;
 $('resultStatus').textContent=accepted?'Материал анықталды':'Сенімділік шектен төмен';
 $('resultLabel').textContent=accepted?LABELS[top.key]:'Анықталмады';
 $('resultConfidence').textContent=pct(top.p);
 $('resultIcon').textContent=accepted?ICONS[top.key]:'?';
 $('result').querySelector('.result-title').classList.toggle('uncertain',!accepted);
 $('recommendation').textContent=accepted?TIPS[top.key]:'Ең ықтимал класс: '+LABELS[top.key]+'. Жарықты жақсартып, қалдықты кадр ортасына қойып қайта түсіріңіз.';
 const container=$('scores');container.replaceChildren();
 for(const {p,key} of rank){
  const row=document.createElement('div');row.className='score';
  const label=document.createElement('span');label.textContent=LABELS[key];
  const value=document.createElement('strong');value.textContent=pct(p);
  const track=document.createElement('div');track.className='score-track';track.setAttribute('aria-hidden','true');
  const fill=document.createElement('div');fill.className='score-fill';fill.style.width=(100*p)+'%';track.append(fill);row.append(label,value,track);container.append(row);
 }
 $('result').hidden=false;back('');
}
async function classify(blob){
 stopCamera();
 const turn=++version;
 $('result').hidden=true;back('Сурет өңделуде…');
 try{
  if(!blob||blob.size===0)throw new Error('Empty image');
  if(blob.size>30*1024*1024)throw new Error('Image too large');
  const {img,url}=await decode(blob);
  if(turn!==version){URL.revokeObjectURL(url);return;}
  if(currentURL)URL.revokeObjectURL(currentURL);currentURL=url;
  $('photo').src=url;$('photo').hidden=false;$('empty').hidden=true;$('resetBtn').hidden=false;
  if(!session)back('Модель дайын болғанша күтіңіз…');
  await loadModel();if(turn!==version)return;
  back('Материал анықталуда…');await new Promise(requestAnimationFrame);
  if(turn!==version)return;
  const input=preprocess(img,config);
  const out=await session.run({image:input});input.dispose();
  const probability=softmax(Array.from(out.logits.data));out.logits.dispose();
  if(turn!==version)return;render(probability);
  if(window.innerWidth<760)$('result').scrollIntoView({behavior:'smooth',block:'nearest'});
 }catch(e){if(turn===version){console.error(e);back('Суретті өңдеу мүмкін болмады. JPG немесе PNG форматындағы басқа суретті көріңіз, не модельді қайта жүктеңіз.',true);}}
}
// iPhone/iPad/Android keep their native photo-capture experience.
// Desktop browsers open a live webcam instead of a file picker.
function useNativeCamera(){
 const ua=navigator.userAgent;
 return navigator.userAgentData?.mobile===true||
  /Android|iPhone|iPad|iPod|Mobile/i.test(ua)||
  (/Macintosh/i.test(ua)&&navigator.maxTouchPoints>1);
}
function stopCamera(){
 cameraRequest++;
 if(cameraStream){cameraStream.getTracks().forEach(track=>track.stop());cameraStream=null;}
 const video=$('liveCamera');
 video.pause();video.srcObject=null;video.hidden=true;
 $('preview').classList.remove('camera-active');
 $('cameraActions').hidden=true;$('sourceActions').hidden=false;
 $('captureBtn').disabled=true;
 $('empty').hidden=!$('photo').hidden;
}
function cameraError(error){
 if(error?.name==='NotAllowedError'||error?.name==='PermissionDeniedError')
  return 'Камераға рұқсат берілмеді. Браузердің сайт параметрлерінде камераға рұқсат беріп, қайта көріңіз немесе Галереяны таңдаңыз.';
 if(error?.name==='NotFoundError'||error?.name==='DevicesNotFoundError')
  return 'Камера табылмады. Камераның қосылғанын тексеріңіз немесе Галереяны таңдаңыз.';
 if(error?.name==='NotReadableError'||error?.name==='TrackStartError'||error?.name==='AbortError')
  return 'Камераны қосу мүмкін болмады. Камераны басқа қолданба пайдаланып жатпағанын тексеріңіз немесе Галереяны таңдаңыз.';
 return 'Камераны қосу мүмкін болмады. Браузер параметрлерін тексеріңіз немесе Галереяны таңдаңыз.';
}
async function startCamera(){
 if(useNativeCamera()){$('camera').click();return;}
 if(!window.isSecureContext||!navigator.mediaDevices?.getUserMedia){
  back('Камераны пайдалану үшін HTTPS арқылы ашыңыз. Немесе Галереядан сурет таңдаңыз.',true);return;
 }
 reset();
 const request=++cameraRequest;
 const video=$('liveCamera');
 $('sourceActions').hidden=true;$('cameraActions').hidden=false;
 $('captureBtn').disabled=true;
 back('Камера қосылуда… Браузер рұқсат сұраса, рұқсат беріңіз.');
 let stream;
 try{
  stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{
   facingMode:{ideal:'environment'},width:{ideal:1280},height:{ideal:720}
  }});
  if(request!==cameraRequest){stream.getTracks().forEach(track=>track.stop());return;}
  cameraStream=stream;
  video.srcObject=stream;video.hidden=false;
  $('empty').hidden=true;$('preview').classList.add('camera-active');
  for(const track of stream.getVideoTracks())track.addEventListener('ended',()=>{
   if(request===cameraRequest){stopCamera();back('Камера ажыратылды. Қайта қосыңыз немесе Галереяны таңдаңыз.',true);}
  });
  await video.play();
  if(request!==cameraRequest)return;
  if(video.videoWidth&&video.videoHeight)$('captureBtn').disabled=false;
  back('Қалдықты кадр ортасына орналастырып, «Фото түсіру» батырмасын басыңыз.');
 }catch(error){
  if(request!==cameraRequest){stream?.getTracks().forEach(track=>track.stop());return;}
  stopCamera();console.warn('Camera unavailable:',error);back(cameraError(error),true);
 }
}
$('liveCamera').addEventListener('loadeddata',()=>{
 const video=$('liveCamera');
 if(cameraStream&&video.videoWidth&&video.videoHeight)$('captureBtn').disabled=false;
});
function capturePhoto(){
 const video=$('liveCamera');
 if(!cameraStream||!video.videoWidth||!video.videoHeight)return;
 $('captureBtn').disabled=true;
 try{
  const canvas=document.createElement('canvas');
  canvas.width=video.videoWidth;canvas.height=video.videoHeight;
  const ctx=canvas.getContext('2d');
  if(!ctx)throw new Error('Canvas unavailable');
  ctx.drawImage(video,0,0,canvas.width,canvas.height);
  stopCamera(); // Release the webcam immediately after capturing one frame.
  const turn=++version;
  back('Сурет өңделуде…');
  canvas.toBlob(blob=>{
   if(turn!==version)return;
   if(blob)classify(blob);
   else back('Фото сақталмады. Қайта түсіріңіз немесе Галереяны таңдаңыз.',true);
  },'image/jpeg',0.92);
 }catch(error){
  stopCamera();console.warn('Capture failed:',error);
  back('Фото түсіру мүмкін болмады. Қайта көріңіз.',true);
 }
}
$('cameraBtn').onclick=startCamera;
$('captureBtn').onclick=capturePhoto;
$('closeCameraBtn').onclick=()=>{stopCamera();back('');};
$('galleryBtn').onclick=()=>{stopCamera();$('gallery').click();};
window.addEventListener('pagehide',stopCamera);
document.addEventListener('visibilitychange',()=>{
 if(document.hidden&&(!$('cameraActions').hidden||cameraStream)){stopCamera();back('');}
});
for(const key of ['camera','gallery'])$(key).onchange=event=>{const f=event.target.files[0];if(f)classify(f);event.target.value='';};
$('resetBtn').onclick=reset;
$('retryBtn').onclick=()=>loadModel().then(()=>{back('Модель дайын. Суретті қайта таңдаңыз.');}).catch(()=>{});
for(const b of document.querySelectorAll('.sample'))b.onclick=async()=>{
 stopCamera();
 const turn=++version;$('result').hidden=true;back('Үлгі сурет жүктелуде…');
 try{const r=await fetch('./sample-'+b.dataset.class+'.png');if(!r.ok)throw new Error('Sample unavailable');const blob=await r.blob();if(turn===version)await classify(blob);}
 catch(e){if(turn===version)back('Үлгі ашылмады. Галереядан сурет таңдаңыз.',true);}
};
const dialog=$('installDialog');
$('installBtn').onclick=()=>{dialog.showModal();};
$('closeDialog').onclick=$('doneDialog').onclick=()=>dialog.close();
dialog.addEventListener('click',e=>{if(e.target===dialog)dialog.close();});
async function registerSW(){
 if(!('serviceWorker' in navigator)||!isSecureContext){$('cacheStatus').textContent='Офлайн орнату үшін HTTPS қажет.';return;}
 try{
  await navigator.serviceWorker.register('./sw.js');
  await navigator.serviceWorker.ready;
  const cache=await caches.open(CACHE_NAME);
  const model=await cache.match(new URL('./model.onnx',location.href));
  $('cacheStatus').textContent=model?'Офлайн файлдар сақталды. Телефон браузері оларды өшірмесе, интернетсіз де пайдалануға болады.':'Файлдар әлі толық сақталмады. Алғаш рет интернетпен ашыңыз.';
 }catch(e){$('cacheStatus').textContent='Офлайн сақтау қолжетімсіз. Интернетпен ашыңыз.';}
}
loadModel().catch(()=>back('Модель жүктелмеді. Интернет байланысын тексеріп, қайта жүктеңіз.',true));
registerSW();
