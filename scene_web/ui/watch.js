'use strict';
(() => {
 const $=id=>document.getElementById(id); let v=null, ticket=0, libs=null, opening=false, latest=null, url=null, manifestName=null, selected=0, follow=true, timer=null, serial=0, fetching=false;
 const status=s=>$('viewer-status').textContent=s;
 const json=async (name, fn=url)=>{const r=await fetch(fn(name),{cache:'no-store'});if(!r.ok)throw Error(`${name}: HTTP ${r.status}`);return r.json();};
 const loadLib=()=>libs||(libs=(async()=>{for(const src of ['https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js','https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js','https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/GLTFLoader.js'])await new Promise((ok,no)=>{const s=document.createElement('script');s.src=src;s.onload=ok;s.onerror=()=>{s.remove();no(Error('Three.js CDN unavailable'));};document.head.append(s);});})().catch(e=>{libs=null;throw e;}));
 function free(o){o.traverse(n=>{n.geometry?.dispose();for(const m of [].concat(n.material||[]))m.dispose();});}
 function dispose(){ticket++;serial++;opening=false;clearInterval(timer);timer=null;if(v){cancelAnimationFrame(v.frame);v.observer.disconnect();v.controls.dispose();free(v.world);v.renderer.dispose();v.renderer.forceContextLoss();}v=null;latest=null;url=null;manifestName=null;selected=0;follow=true;fetching=false;$('viewport').replaceChildren();$('reset-view').disabled=true;$('open-viewer').disabled=false;status('Open watch để xem timeline 3D.');$('watch-info').textContent='';$('watch-pose').textContent='Pose: —';$('watch-grad-status').textContent='Select an GD iteration.';$('watch-mast3r-first').hidden=true;$('watch-mast3r-second').hidden=true;$('watch-mast3r-first-info').textContent='';} function matrix(a){return new THREE.Matrix4().set(...a.flat());}
 function vec(a){return new THREE.Vector3(...a);}
 function apply(n,m){n.matrixAutoUpdate=false;n.matrix.copy(m);n.matrixWorldNeedsUpdate=true;}
 // Convert additive rotation-vector velocity to spatial angular velocity:
 // omega = J_left(r) dr, since R = exp([r]x) R_base.
 function angularVelocity(r,dr){
   const a=r.length(),a2=a*a;
   const A=a<1e-4?.5-a2/24:(1-Math.cos(a))/a2;
   const B=a<1e-4?1/6-a2/120:(a-Math.sin(a))/(a2*a);
   const cross=r.clone().cross(dr);
   return dr.clone().addScaledVector(cross,A).addScaledVector(r.clone().cross(cross),B);
 }
 function drawGradient(vv,d,frame,pose){
   const label=$('watch-grad-status');
   const row=frame?.row, radius=Number(d?.optimizer?.radius), theta=row?.theta;
   const observation=d?.optimizer?.observation_mode==='pose_prior'?'prior':'correspondence';
   $('watch-grad-observation-label').textContent=observation==='prior'?'Pose prior':'Image + depth (MASt3R)';
   const keys=['collision','contact','gravity','desperate_push'].filter(k=>$('watch-grad-'+k).checked);
   if($('watch-grad-observation').checked)keys.push(observation);
   if(!keys.length){label.textContent='No gradient terms selected';return;}
   if(!pose||!row||!Array.isArray(theta)||theta.length!==6||!theta.every(Number.isFinite)||!(radius>0)||!keys.every(k=>Array.isArray(row.weighted_gradients?.[k])&&row.weighted_gradients[k].length===6&&row.weighted_gradients[k].every(Number.isFinite))){label.textContent='No gradient recorded at this frame (terminal / non-GD)';return;}
   const dir=Array.from({length:6},(_,j)=>-keys.reduce((sum,k)=>sum+row.weighted_gradients[k][j],0));
   const t=vec(dir.slice(0,3)).multiplyScalar(radius), omega=angularVelocity(vec(theta.slice(3)),vec(dir.slice(3)));
   const rot=new THREE.Matrix3().setFromMatrix4(vv.W), origin=vec(pose.translation).applyMatrix4(vv.W);
   const gain=10**Number($('watch-grad-gain').value);
   function arrow(vector,color,factor){
     const world=vector.clone().applyMatrix3(rot), norm=world.length(), length=norm*factor*gain;
     if(!Number.isFinite(length)||length<1e-9)return;
     // ArrowHelper shares internal geometry; clone before generic overlay disposal.
     const a=new THREE.ArrowHelper(world.normalize(),origin,length,color,Math.min(length*.25,radius*.12),Math.min(length*.14,radius*.065));
     a.line.geometry=a.line.geometry.clone();a.cone.geometry=a.cone.geometry.clone();
     a.line.material.depthTest=false;a.cone.material.depthTest=false;a.renderOrder=20;a.line.renderOrder=20;a.cone.renderOrder=20;
     vv.overlay.add(a);
   }
   arrow(t,0x64ff70,1);arrow(omega,0xff62bf,radius);
   const fmt=x=>Number(x).toPrecision(4);
   label.textContent=`|dt/dε| ${fmt(t.length())} m · |ω| ${fmt(omega.length()*180/Math.PI)}° · gain ×${fmt(gain)} · ${keys.join(" + ")} · not GD step`;
   return {selected:keys,negative_weighted_gradient_theta:dir,translation_camera_m:t.toArray(),rotation_spatial_camera_rad:omega.toArray(),display_gain:gain,actual_gd_delta_theta:row.gd_delta??row.adam_delta??null};
 }
 function list(doc){const rows=[{key:'sam3d',label:'SAM3D · all objects'}];if(doc.assets.some(a=>a.first))rows.push({key:'first',label:'MASt3R 1 · all objects'});if(doc.status==='assembling'||doc.status==='complete'){rows.push({key:'structure',label:'Start assembly · structure only'});for(const id of doc.order){if(!doc.completed.includes(id)&&id!==doc.current)break;rows.push({key:id,label:`Insert ${id} · ${doc.assets.find(a=>a.id===id)?.name||''}`});}if(doc.status==='complete')rows.push({key:'final',label:'Final · accepted objects'});}return rows;}
 function options(el,rows,choice){if(el.dataset.keys!==rows.map(r=>r.key).join('|')){el.replaceChildren(...rows.map(r=>new Option(r.label,r.key)));el.dataset.keys=rows.map(r=>r.key).join('|');}el.value=choice;}
 function selectRows(){if(!v||!latest)return;let rows=list(latest);if(follow)selected=rows.length-1;selected=Math.min(selected,rows.length-1);options($('watch-stage'),rows,rows[selected].key);return rows[selected];}
 function clearOverlay(){if(!v)return;v.sliceContext=null;if(v.sliceGroup){v.sliceGroup.traverse(n=>n.material?.map?.dispose());v.sliceGroup=null;}for(const child of [...v.overlay.children]){v.overlay.remove(child);free(child);}}
 function points(arr,color,size,transform){if(!arr?.length)return;const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(arr.flat(),3));const p=new THREE.Points(g,new THREE.PointsMaterial({color,size,sizeAttenuation:true,depthTest:false,transparent:true,opacity:.85}));if(transform)apply(p,transform);v.overlay.add(p);}
 function lines(a,b,color,transform){if(!a?.length||a.length!==b?.length)return;const data=[];for(let i=0;i<a.length;i++)data.push(...a[i],...b[i]);const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(data,3));const o=new THREE.LineSegments(g,new THREE.LineBasicMaterial({color,transparent:true,opacity:.45,depthTest:false}));if(transform)apply(o,transform);v.overlay.add(o);}
 function box(b,color,m){if(!b)return;const o=new THREE.Box3Helper(new THREE.Box3(vec(b[0]),vec(b[1])),color); // helper computes its own matrix; wrap in a fixed transform
 const group=new THREE.Group();apply(group,m);group.add(o);v.overlay.add(group);}
 function axes(m,scale){const a=new THREE.AxesHelper(scale);apply(a,m);v.overlay.add(a);}
 // Same clamped trilinear query and outside-domain extension as sdf_query.py.
 function querySDF(field,grid,q){
   const shape=field.original_shape, b=q.map((x,j)=>Math.min(shape[j]-1,Math.max(0,x))), lo=b.map((x,j)=>Math.min(Math.floor(x),shape[j]-2)), f=b.map((x,j)=>x-lo[j]);
   let d=0;for(let x=0;x<2;x++)for(let y=0;y<2;y++)for(let z=0;z<2;z++){
     const i=((lo[0]+x)*shape[1]+lo[1]+y)*shape[2]+lo[2]+z;
     d+=grid[i]*(x?f[0]:1-f[0])*(y?f[1]:1-f[1])*(z?f[2]:1-f[2]);
   }
   const outside=Math.hypot(...q.map((x,j)=>x-b[j]))*field.pitch;
   return outside>0?Math.max(0,d)+outside:d;
 }
 async function getGrid(vv,id,field){
   if(vv.gridId!==id){vv.gridId=id;vv.gridPromise=fetch(url(`${id}-watch-sdf.bin`),{cache:'no-store'}).then(async r=>{
     if(!r.ok)throw Error(`SDF grid: HTTP ${r.status}`);const buf=await r.arrayBuffer();
     if(buf.byteLength!==4*field.original_shape.reduce((a,b)=>a*b,1))throw Error('SDF grid shape mismatch');return new Float32Array(buf);
   });}const pending=vv.gridPromise;try{return await pending;}catch(e){if(vv.gridPromise===pending){vv.gridId=null;vv.gridPromise=null;}throw e;}
 }
 function fieldBounds(field,m){
   const corners=[],hi=field.origin.map((x,j)=>x+(field.original_shape[j]-1)*field.pitch);
   for(const x of [field.origin[0],hi[0]])for(const y of [field.origin[1],hi[1]])for(const z of [field.origin[2],hi[2]]){
     const q=[x,y,z];corners.push(vec(field.axes.map(row=>row.reduce((sum,t,j)=>sum+t*q[j],0))).applyMatrix4(m));}
   for(const p of [...field.surface,...field.interior])corners.push(vec(p).applyMatrix4(m));
   const b=new THREE.Box3().setFromPoints(corners);return [b.min.toArray(),b.max.toArray()];
 }
 function renderSlice(){
   if(!v)return;const vv=v,ctx=vv.sliceContext, enabled=$('watch-sdf').checked;
   $('watch-slice-controls').style.display=enabled?'flex':'none';
   if(vv.sliceGroup){vv.overlay.remove(vv.sliceGroup);vv.sliceGroup.traverse(n=>n.material?.map?.dispose());free(vv.sliceGroup);vv.sliceGroup=null;}
   if(!enabled||!ctx){$('watch-slice-label').textContent='No solid SDF selected';return;}
   const {field,grid,m,bounds}=ctx,[lo,hi]=bounds,axis=Number($('watch-slice-axis').value), other=[0,1,2].filter(j=>j!==axis),[u,w]=other;
   const t=Number($('watch-slice-pos').value)/1000,cut=lo[axis]+t*(hi[axis]-lo[axis]),range=Number($('watch-slice-range').value)/100;
   const scale=new THREE.Vector3().setFromMatrixColumn(m,0).length(), inv=m.clone().invert(), N=96, pixels=new Uint8Array(N*N*4);let min=Infinity,max=-Infinity;
   const coord=(a,b,z)=>{const p=[0,0,0];p[axis]=z;p[u]=lo[u]+a*(hi[u]-lo[u]);p[w]=lo[w]+b*(hi[w]-lo[w]);return p;};
   for(let y=0;y<N;y++)for(let x=0;x<N;x++){
     const p=vec(coord(x/(N-1),y/(N-1),cut)).applyMatrix4(inv).toArray();
     const q=field.origin.map((o,j)=>(p.reduce((sum,val,k)=>sum+val*field.axes[k][j],0)-o)/field.pitch);
     const d=querySDF(field,grid,q)*scale;min=Math.min(min,d);max=Math.max(max,d);
     const f=Math.tanh(Math.abs(d)/range), c=d<0?[208,0,0]:[0,74,255],i=4*(y*N+x);
     for(let k=0;k<3;k++)pixels[i+k]=Math.round(255+(c[k]-255)*f);pixels[i+3]=255;
   }
   const tex=new THREE.DataTexture(pixels,N,N,THREE.RGBAFormat);tex.encoding=THREE.sRGBEncoding;tex.magFilter=THREE.LinearFilter;tex.minFilter=THREE.LinearFilter;tex.needsUpdate=true;
   const group=new THREE.Group();vv.sliceGroup=group;vv.overlay.add(group);
   function rect(z){return [coord(0,0,z),coord(1,0,z),coord(1,1,z),coord(0,1,z)];}
   // Heatmap on the minimum AABB face, not at the moving cursor.
   const geom=new THREE.BufferGeometry();geom.setAttribute('position',new THREE.Float32BufferAttribute(rect(lo[axis]-(hi[axis]-lo[axis])*0.001).flat(),3));geom.setAttribute('uv',new THREE.Float32BufferAttribute([0,0,1,0,1,1,0,1],2));geom.setIndex([0,1,2,0,2,3]);
   const heat=new THREE.Mesh(geom,new THREE.MeshBasicMaterial({map:tex,side:THREE.DoubleSide,depthTest:false,depthWrite:false,toneMapped:false}));heat.renderOrder=20;group.add(heat);
   const outline=new THREE.BufferGeometry().setFromPoints(rect(cut).map(vec));const cursor=new THREE.LineLoop(outline,new THREE.LineBasicMaterial({color:0x00ffff,depthTest:false,depthWrite:false}));cursor.renderOrder=21;group.add(cursor);
   const g=new THREE.BufferGeometry().setFromPoints([vec(coord(0,0,lo[axis])),vec(coord(0,0,hi[axis]))]);const track=new THREE.Line(g,new THREE.LineBasicMaterial({color:0x00ffff,depthTest:false}));track.renderOrder=21;group.add(track);
   const marker=new THREE.Mesh(new THREE.SphereGeometry(Math.max(...hi.map((h,j)=>h-lo[j]))*.012,12,8),new THREE.MeshBasicMaterial({color:0x00ffff,depthTest:false}));marker.position.copy(vec(coord(0,0,cut)));marker.renderOrder=22;group.add(marker);
   $('watch-slice-label').textContent=`${'XYZ'[axis]}=${cut.toFixed(3)} m · ${Math.round(t*100)}% · range ±${(range*100).toFixed(1)} cm · slice min/max ${(min*100).toFixed(2)} / ${(max*100).toFixed(2)} cm`;
 }
 async function getCloud(vv){if(!vv.cloud)vv.cloud=json('watch-moge.json').catch(e=>{vv.cloud=null;throw e;});return vv.cloud;}
 function setPose(a,pose,show){const n=v.nodes[a.id];if(!n)return; n.visible=show&&(a.kind!=='plane'||$('watch-planes').checked)&&$('watch-mesh').checked; if(pose)apply(n,v.W.clone().multiply(matrix(pose.matrix)));}
 // Pose of the normalized proxy in Manhattan world coordinates. Euler XYZ in degrees.
 function showPose(pose,vv){
   const el=$('watch-pose');
   if(!pose){el.textContent='Pose: —';return;}
   const t=new THREE.Vector3(),q=new THREE.Quaternion(),s=new THREE.Vector3();
   vv.W.clone().multiply(matrix(pose.matrix)).decompose(t,q,s);
   const r=new THREE.Euler().setFromQuaternion(q,'XYZ');
   const fmt=x=>Number.isFinite(x)?x.toFixed(4):'—';
   el.textContent=`tx ${fmt(t.x)} | ty ${fmt(t.y)} | tz ${fmt(t.z)} | rx ${fmt(r.x*180/Math.PI)} | ry ${fmt(r.y*180/Math.PI)} | rz ${fmt(r.z*180/Math.PI)} | s ${fmt(s.x)}`;
 }
 async function getEvidence(vv){
   if(!vv.evidence)vv.evidence=json('contact-evidence.json').catch(e=>{vv.evidence=null;throw e;});
   return vv.evidence;
 }
 function format(o){return JSON.stringify(o,(k,x)=>typeof x==='number'?Number(x.toPrecision(6)):x,2);}

 function setWatchImage(id, src, alt, empty){const img=$(id), emptyEl=$(`${id}-empty`);if(!img||!emptyEl)return;if(src){if(img.getAttribute('src')!==src)img.src=src;img.alt=alt;img.hidden=false;emptyEl.hidden=true;}else{img.removeAttribute('src');img.hidden=true;emptyEl.textContent=empty;emptyEl.hidden=false;}}
 function showMatchingPanel(asset, detail, pass){
 const prefix=`watch-mast3r-${pass}`,panel=$(prefix),statusEl=$(`${prefix}-status`),info=$(`${prefix}-info`);
 if(!asset||asset.kind==='plane'){panel.hidden=true;return;}
 panel.hidden=false;
 const visuals=detail?.[`${pass}_visuals`]||asset?.[`mast3r_${pass}_visuals`]||null;
 const match=detail?.[`${pass}_match`]||asset?.[`${pass}_match`]||null;
 for(const key of ['source','target','pairs'])setWatchImage(`${prefix}-${key}`,visuals?.[key]?url(visuals[key]):'',`MASt3R ${pass} ${key} · ${asset.id}`,`Chưa lưu ảnh ${key}`);
 statusEl.textContent=match?.reason||visuals?.meta?.status||match?.status||(visuals?'saved':'missing');
 info.textContent=format({object:asset.id,name:asset.name,status:visuals?.meta?.status??match?.status??null,inliers:visuals?.meta?.inliers??match?.inliers??null,mask_coverage:match?.ransac?.mask_coverage??visuals?.meta?.mask_coverage??null,raw_matches:visuals?.meta?.raw_matches??null,valid_matches:visuals?.meta?.valid_matches??null,crop_size_wh:visuals?.meta?.crop_size_wh??null,target_box_xyxy:visuals?.meta?.target_box??null,source_box_xyxy:visuals?.meta?.source_box??null});
 }
 async function getObject(id,live){if(!v)return null;if(!live&&v.docs.has(id))return v.docs.get(id);const d=await json(`${id}-watch.json`);v.docs.set(id,d);return d;}
 async function getField(id){if(!v.fields.has(id))v.fields.set(id,await json(`${id}-watch-field.json`));return v.fields.get(id);}
 async function getFirst(id){if(!v.first.has(id))v.first.set(id,await json(`${id}-watch-first.json`).catch(()=>null));return v.first.get(id);}
 function frames(d){if(!d)return [];const before=d.stages.filter(s=>s.stage!=='acceptance');return [...before,...d.iterations.map(r=>({stage:'gd',pose:r.pose,row:r})),...d.stages.filter(s=>s.stage==='acceptance')];}
 async function draw(resetIter=false){if(!v||!latest)return;const my=++serial, vv=v, doc=latest, stage=selectRows();if(!stage)return;let d=null, frame=null;const id=stage.key, isInsert=doc.order.includes(id);try{if(isInsert){d=await getObject(id,id===doc.current);if(my!==serial||v!==vv)return;const f=frames(d);if(!f.length)return;const slider=$('watch-iter');slider.max=f.length-1;if(follow||resetIter)slider.value=follow?f.length-1:0;frame=f[Math.min(Number(slider.value),f.length-1)];}else{$('watch-iter').max=0;$('watch-iter').value=0;}
 const available=doc.assets.filter(a=>id==='sam3d'||id==='first'||a.kind==='plane'||(id==='final'?doc.committed[a.id]:d?.fixed_ids.includes(a.id)||a.id===id));const choices=available.map(a=>({key:a.id,label:`${a.id} · ${a.name}`}));let chosen=isInsert?id:$('watch-object').value;if(!choices.some(a=>a.key===chosen))chosen=choices.find(a=>a.key.startsWith('object_'))?.key||choices[0]?.key||'';options($('watch-object'),choices,chosen);$('watch-object').disabled=isInsert;
 const focus=$('watch-contact-only').checked&&!!chosen;
 let contacts=null;
 if(focus){try{const evidence=await getEvidence(vv);if(my!==serial||v!==vv)return;
 contacts=new Set(evidence.filter(e=>e.a===chosen||e.b===chosen).map(e=>e.a===chosen?e.b:e.a));
 $('watch-contact-status').textContent=`Contact evidence: ${contacts.size} neighbours (visible stage only)`;
 }catch(e){if(my!==serial||v!==vv)return;$('watch-contact-status').textContent='Contact filter unavailable: '+e.message;}}
 else $('watch-contact-status').textContent='';
 const visibleInFocus=aid=>!contacts||aid===chosen||contacts.has(aid);
 const poses={};for(const a of doc.assets){let pose=null;if(id==='sam3d')pose=a.sam3d;else if(id==='first')pose=a.first||a.sam3d;else if(a.kind==='plane')pose=a.sam3d;else if(id==='final'||d?.fixed_ids.includes(a.id))pose=doc.committed[a.id];else if(a.id===id)pose=frame?.pose;poses[a.id]=pose;setPose(a,pose,!!pose&&visibleInFocus(a.id));}vv.world.updateMatrixWorld(true);clearOverlay();
 $('watch-slice-controls').style.display=$('watch-sdf').checked?'flex':'none';$('watch-slice-label').textContent='No solid SDF selected';const a=doc.assets.find(a=>a.id===chosen), pose=poses[chosen];let detail={stage:frame?.stage||stage.label,object:chosen,pose,proxy_triangles:a?.faces};if(d){detail={...detail,match1:d.first_match,match2:d.second_match,reference:d.reference,optimizer:d.optimizer,iteration:frame.row,acceptance:frame.stage==='acceptance'?d.result:undefined,failure:d.failure};}else if(id==='first')detail.match=a?.first_match;
 $('watch-label').textContent=frame?`${frame.stage}${frame.row?' · iteration '+frame.row.step:''} · ${Number($('watch-iter').value)+1}/${Number($('watch-iter').max)+1}`:stage.label;$('watch-info').textContent=format(detail);
 showMatchingPanel(a,d,'first');showMatchingPanel(a,d,'second');
 showPose(pose,vv);detail.gradient_descent=drawGradient(vv,d,frame,pose);$('watch-info').textContent=format(detail);
 const referenceReady=!!d?.reference&&['reference_alignment','gd','acceptance'].includes(frame?.stage);
 const neighbours=referenceReady?[...new Set(d.reference.neighbours||[])].filter(n=>n!==chosen&&d.fixed_ids.includes(n)):[];
 if(['watch-moge-before','watch-moge-after','watch-neighbours-before','watch-neighbours-after'].some(k=>$(k).checked)){
 try{const cloud=await getCloud(vv);if(my!==serial||v!==vv)return;
 const raw=cloud.objects[chosen], mapped=referenceReady?vv.W.clone().multiply(matrix(d.reference.matrix)):null;
 if($('watch-moge-before').checked)points(raw,0xffed22,.012,vv.W);
 if($('watch-moge-after').checked&&mapped)points(raw,0xff20ed,.012,mapped);
 for(const n of neighbours){const pts=cloud.objects[n];
 if($('watch-neighbours-before').checked)points(pts,0xff921f,.012,vv.W);
 if($('watch-neighbours-after').checked&&mapped)points(pts,0x20eaff,.012,mapped);
 }
 detail.moge={reference_available:referenceReady,reference_status:referenceReady?d.reference.status:null,object_points:raw?.length||0,anchor_points:Object.fromEntries(neighbours.map(n=>[n,cloud.objects[n]?.length||0]))};
 $('watch-info').textContent=format(detail);
 }catch(e){if(my!==serial||v!==vv)return;detail.moge_error=e.message;$('watch-info').textContent=format(detail);}}
 if(!a||!pose)return;const m=vv.W.clone().multiply(matrix(pose.matrix));if($('watch-ref').checked){axes(m,.3);if(d?.reference&&['reference_alignment','gd','acceptance'].includes(frame?.stage)){const F=matrix(d.reference.matrix);axes(vv.W.clone(),.4);axes(vv.W.clone().multiply(F),.4);}}
 if($('watch-box').checked&&frame?.row){const B=d.optimizer?.box_space==='manhattan_world'?new THREE.Matrix4():vv.W;box(frame.row.moving_box,0xffc355,B);for(const [other,b] of Object.entries(d.optimizer?.fixed_boxes||{}))if(visibleInFocus(other))box(b,frame.row.pairs?.[other]?.collision?0xff5252:0x6599ad,B);}
 let field=null;if(a.kind!=='plane'&&($('watch-sdf').checked||$('watch-surface-samples').checked||$('watch-interior-samples').checked||($('watch-box').checked&&!frame?.row))){field=await getField(a.id);if(my!==serial||v!==vv)return;if($('watch-sdf').checked){try{const grid=await getGrid(vv,a.id,field);if(my!==serial||v!==vv)return;const bounds=frame?.row&&d.optimizer?.box_space==='manhattan_world'?frame.row.moving_box:fieldBounds(field,m);vv.sliceContext={field,grid,m,bounds};renderSlice();detail.sdf={repair:field.repair,negative_nodes:field.negative_nodes,positive_nodes:field.positive_nodes,grid_shape:field.original_shape,pitch_local:field.pitch};}catch(e){if(my!==serial||v!==vv)return;detail.sdf_error=e.message;$('watch-slice-label').textContent=e.message;}$('watch-info').textContent=format(detail);}if($('watch-surface-samples').checked)points(field.surface,0xf5cb65,.012,m);if($('watch-interior-samples').checked)points(field.interior,0xdb78fa,.013,m);if($('watch-box').checked&&!frame?.row)box(fieldBounds(field,m),0xffc355,new THREE.Matrix4());}
 if($('watch-pairs').checked&&a.kind!=='plane'){let pair=null;if(id==='first')pair=await getFirst(a.id);else if(d){pair=frame.stage==='insert'?d.first_pairs:frame.stage==='mast3r_second'?d.second_pairs:d.mapped_pairs||d.second_pairs;}if(my!==serial||v!==vv)return;if(pair?.xyz&&pair.target_xyz){const src=pair.xyz.map(p=>vec(p).applyMatrix4(matrix(pose.matrix)).toArray());points(src,0xffb24d,.015,vv.W);points(pair.target_xyz,0x61e9ff,.015,vv.W);lines(src,pair.target_xyz,0xe3ad6a,vv.W);}if(d?.anchors&&['reference_alignment','gd','acceptance'].includes(frame?.stage)){const an=d.anchors;const p=an.p||[],q=an.q||[];points(p,0xc978ff,.015,vv.W);points(q,0x77ff88,.015,vv.W);lines(p,q,0x8bbf91,vv.W);}}
 status('World-space watch · SDF slice: red inside / blue outside / white zero; cyan cursor · MoGe object yellow/magenta: original/mapped; anchors orange/cyan: original/mapped · orange: mesh points / cyan: target · purple/green: anchor p/q. AABB: '+(frame?.row&&d.optimizer?.box_space!=='manhattan_world'?'legacy camera axes':'Manhattan world axes')+'.');
 }catch(e){if(my===serial&&v===vv)status(e.message);}}
 async function open(fn){if(opening||v)return;opening=true;url=fn;const my=++ticket;$('open-viewer').disabled=true;status('Loading shared proxy…');try{await loadLib();const doc=await json(manifestName||'watch-base.json',fn).catch(()=>json('watch-base.json',fn));const r=await fetch(fn('watch.glb'));if(!r.ok)throw Error('watch.glb unavailable');const bytes=await r.arrayBuffer();const gltf=await new Promise((ok,no)=>new THREE.GLTFLoader().parse(bytes,'',ok,no));if(my!==ticket){free(gltf.scene);return;}const T=THREE,host=$('viewport'),world=new T.Scene();world.background=new T.Color('#20262b');const camera=new T.PerspectiveCamera(45,1,.001,1000), renderer=new T.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.outputEncoding=T.sRGBEncoding;host.replaceChildren(renderer.domElement);const controls=new T.OrbitControls(camera,renderer.domElement);controls.enableDamping=true;world.add(new T.HemisphereLight(0xffffff,0x777777,1.5));const light=new T.DirectionalLight(0xffffff,1.5);light.position.set(3,5,4);world.add(light,gltf.scene);const overlay=new T.Group();world.add(overlay);const W=matrix(doc.camera.camera_to_world),nodes={};for(const a of doc.assets){nodes[a.id]=gltf.scene.getObjectByName('asset_'+a.id);if(!nodes[a.id])throw Error('Missing proxy '+a.id);}const resize=()=>{const w=host.clientWidth,h=host.clientHeight;if(w&&h){renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix();}};const observer=new ResizeObserver(resize);observer.observe(host);resize();v={world,renderer,camera,controls,observer,frame:0,W,nodes,overlay,docs:new Map(),fields:new Map(),first:new Map()};latest=doc;const vv=v;vv.reset=()=>{controls.enabled=true;camera.matrixAutoUpdate=true;const b=new T.Box3();for(const n of Object.values(nodes))if(n.visible)b.expandByObject(n);if(b.isEmpty())return;const s=b.getBoundingSphere(new T.Sphere()),r=Math.max(s.radius,.05);controls.target.copy(s.center);camera.position.copy(s.center).add(new T.Vector3(1,.7,1.3).normalize().multiplyScalar(r*3.5));camera.near=r/1000;camera.far=r*100;camera.updateProjectionMatrix();controls.update();};$('reset-view').disabled=false;await draw();vv.reset();function animate(){if(v!==vv)return;vv.frame=requestAnimationFrame(animate);if(!document.hidden){if(controls.enabled)controls.update();renderer.render(world,vv.original||camera);}}animate();status('Ready · shared proxy loaded');}catch(e){if(my===ticket){dispose();status(e.message);}}finally{if(my===ticket){opening=false;$('open-viewer').disabled=false;}}}
 async function refresh(fn,name){url=fn;manifestName=name;if(!v||fetching)return;const vv=v;fetching=true;try{const d=await json(name,fn);if(v!==vv)return;const changed=JSON.stringify(d)!==JSON.stringify(latest);for(const id of d.completed||[])if(!latest.completed.includes(id))vv.docs.delete(id);latest=d;if(changed||d.current)await draw();}catch(e){if(v===vv)status(e.message);}finally{if(v===vv)fetching=false;}}
 function move(delta){if(!v)return;follow=false;const s=$('watch-iter'),i=Number(s.value)+delta;if(i>=0&&i<=Number(s.max)){s.value=i;draw();}else{const n=selected+delta;if(n<0||n>=list(latest).length){clearInterval(timer);timer=null;$('watch-play').textContent='Play';return;}selected=n;draw(true);}}
 window.addEventListener('DOMContentLoaded',()=>{$('watch-slice-controls').style.display='none';$('watch-slice-controls').hidden=false;for(const id of ['watch-slice-axis','watch-slice-pos','watch-slice-range'])$(id).oninput=renderSlice;$('watch-stage').onchange=()=>{follow=false;selected=list(latest).findIndex(r=>r.key===$('watch-stage').value);draw(true);};$('watch-iter').oninput=()=>{follow=false;draw();};$('watch-prev').onclick=()=>move(-1);$('watch-next').onclick=()=>move(1);$('watch-live').onclick=()=>{follow=true;draw();};$('watch-play').onclick=()=>{if(timer){clearInterval(timer);timer=null;$('watch-play').textContent='Play';}else{follow=false;timer=setInterval(()=>move(1),160);$('watch-play').textContent='Pause';}};for(const id of ['watch-grad-observation','watch-grad-collision','watch-grad-contact','watch-grad-gravity','watch-grad-desperate_push','watch-object','watch-mesh','watch-sdf','watch-moge-before','watch-moge-after','watch-neighbours-before','watch-neighbours-after','watch-box','watch-ref','watch-pairs','watch-surface-samples','watch-interior-samples','watch-planes','watch-contact-only'])$(id).onchange=()=>draw();$('watch-grad-gain').oninput=()=>draw();$('wireframe').onchange=()=>{if(v)for(const n of Object.values(v.nodes))n.traverse(o=>{if(o.isMesh)for(const m of [].concat(o.material))m.wireframe=$('wireframe').checked;});};$('reset-view').onclick=()=>{if(v){v.original=null;v.reset();}};$('original-camera').onclick=()=>{if(!v)return;const c=new THREE.PerspectiveCamera();apply(c,v.W);c.updateMatrixWorld(true);c.projectionMatrix.copy(matrix(latest.camera.projection));c.projectionMatrixInverse.copy(c.projectionMatrix).invert();v.original=c;};});
 window.SceneWatch={open,refresh,dispose};
})();
