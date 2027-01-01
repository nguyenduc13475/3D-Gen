'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const phases = {depth:'MoGe-2 · Depth',auto_segment:'RAM++ / SAM3 · Masks',generate:'SAM3D · Meshes',render:'Geometry preparation',match:'MASt3R · Two passes',initialize:'Bottom-height ordering',assemble:'GD · Sequential assembly',finalize:'Export scene'};
  const tail = location.pathname.split('/').filter(Boolean).pop();
  let sid = /^[a-f0-9]{12}$/.test(tail || '') ? tail : null;
  let settingsJob = null;
  let state = null, busy = false, poll = null, selectedFile = null, objectURL = null;
  let job = null, outputKey = '';
  let obsKey = '', contactRows = [];
  let refKey = '', refDoc = null;
  let galleryKey = '', galleryRows = [], gallerySerial = 0;
  const base = () => `/api/scenes/${sid}/assembly`;
  const artifact = name => `${base()}/runs/${job}/${name}`;
  const active = () => ['queued','running'].includes(state?.status);
  const error = message => { $('error').textContent = message || ''; $('error').hidden = !message; };
  const text = (id, value) => { $(id).textContent = value ?? ''; };
  const num = (v, n=3) => Number.isFinite(v) ? v.toFixed(n) : '—';
  async function api(path, options={}) {
    const response = await fetch(path, {cache:'no-store', signal:AbortSignal.timeout(30000), ...options});
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : data.detail ? JSON.stringify(data.detail) : `HTTP ${response.status}`);
    return data;
  }
  function setImage(id, src) {
    const node = $(id);
    if (node.getAttribute('src') !== src) node.src = src;
    node.hidden = false;
    if ($(id+'-empty')) $(id+'-empty').hidden = true;
  }
  function resetJob() {
    job = state?.job || null; outputKey = ''; obsKey = ''; contactRows = [];
    refKey = ''; refDoc = null; $('obs-ref-card').hidden = true;
    $('observation-panel').hidden = true;
    galleryKey = ''; galleryRows = []; ++gallerySerial; $('report-image-panel').hidden = true;
    $('report-image-preview').removeAttribute('src'); $('report-image-preview').hidden = true;
    for (const id of ['report-image-download','report-image-open','report-image-group-zip','report-image-all-zip']) { $(id).hidden = true; $(id).removeAttribute('href'); }
    $('report-image-group').replaceChildren(); $('report-image-select').replaceChildren();
    $('report-image-empty').hidden = false; text('report-image-empty','Choose an image.'); text('report-image-note',''); text('report-image-count','');
    $('viewer-panel').hidden = true;
    window.SceneWatch.dispose();
  }
  function link(name, label=name, primary=false) {
    const a = document.createElement('a'); a.href = artifact(name); a.textContent = label;
    a.className = primary ? 'button primary small' : 'file-link'; a.download = name; return a;
  }
  function previewImage(id, url) {
    setImage(id, url); $(id+'-link').href = url;
  }
  function showContact() {
    const index = Number($('obs-pair').value), row = contactRows[index];
    $('obs-contact').hidden = !row; $('obs-contact-link').hidden = !row;
    if (!row) { text('obs-contact-info','No candidate pairs available.'); return; }
    previewImage('obs-contact',artifact(`observations/contact.png?pair=${index}`));
    text('obs-contact-info',`${row.decision} · score ${num(row.score)} · median nearest gap ${num(row.gap)} m · tolerance ${num(row.tolerance)} m`);
  }
  $('obs-pair').onchange = showContact;
  function showReference() {
    const i = Number($('obs-ref-select').value), ids = Object.keys(refDoc?.parents || {}), child = ids[i];
    $('obs-ref').hidden = !child; $('obs-ref-link').hidden = !child;
    if (!child) { text('obs-ref-info','No objects available.'); text('obs-ref-pairs',''); return; }
    previewImage('obs-ref',artifact(`observations/reference.png?pair=${i}&v=${encodeURIComponent(refKey)}`));
    const applied = refDoc.applied?.[child];
    text('obs-ref-info',`${refDoc.parents[child] || 'Camera'} → ${child} · bounds: ${refDoc.bounds_source === 'mast3r_first_mesh' ? 'pass-1 mesh' : 'observed depth (legacy)'} · applied: ${applied ? (applied.neighbours?.join(', ') || 'Camera')+' / '+applied.reason : 'see image'}`);
    const rows = refDoc.pairs?.[child];
    text('obs-ref-pairs', rows ? (rows.map(r => `${r.parent} → ${child}: ${r.reason}${r.rank ? ' (rank '+r.rank+')' : ''}\n  earlier=${r.earlier} | height ratio=${num(r.height_ratio)} [0.5–1.5] | base inside=${num(r.base_fraction*100,1)}% [≥25% or centre inside] | centre inside=${r.base_center_inside ?? '—'} | top gap=${num(r.top_gap)} m | footprint parent/child=${num(r.parent_footprint_area)}/${num(r.child_footprint_area)} m² | size OK=${r.footprint_size_ok ?? '—'} | bottom height=${num(r.bottom_height)} m`).join('\n\n') || 'No other solid objects.') : 'Pair diagnostics unavailable for this older run. Rerun Assembly.');
  }
  $('obs-ref-select').onchange = showReference;
  function renderReference(completed) {
    const done = completed.includes('assemble');
    $('obs-ref-card').hidden = !done || !job;
    if (!done || !job) return;
    const key = `${sid}/${job}`;
    if (refKey === key) return;
    refKey = key; refDoc = null; $('obs-ref').hidden = true; $('obs-ref-link').hidden = true;
    $('obs-ref-select').replaceChildren(); text('obs-ref-info','Loading references…'); text('obs-ref-pairs','');
    api(artifact('support-reference.json')).then(doc=>{
      if(refKey !== key) return;
      refDoc = doc;
      const ids = Object.keys(doc.parents || {});
      $('obs-ref-select').replaceChildren(...ids.map((id,i)=>option(String(i),`${doc.parents[id] || 'Camera'} → ${id}`)));
      const first = ids.findIndex(id=>doc.parents[id]);
      $('obs-ref-select').value = String(Math.max(0,first));
      showReference();
    }).catch(()=>{if(refKey===key)text('obs-ref-info','Reference data unavailable. Rerun Assembly if needed.');});
  }
  function renderObservations(completed) {
    const depth = completed.includes('depth'), seg = completed.includes('auto_segment');
    $('observation-panel').hidden = !job || (!depth && !seg) || !!selectedFile;
    const key = `${sid}/${job}/${depth}/${seg}`;
    if (!job || key === obsKey) return;
    obsKey = key;
    $('obs-depth-card').hidden = !depth; $('obs-mask-card').hidden = !seg;
    $('obs-contact-card').hidden = !seg;
    if (depth) previewImage('obs-depth',artifact('observations/depth.png'));
    if (!seg) return;
    previewImage('obs-mask',artifact('instances.png'));
    $('obs-contact-sheet').href = artifact('contact-evidence.png');
    contactRows = []; $('obs-pair').replaceChildren(); $('obs-contact').hidden = true;
    $('obs-contact-link').hidden = true; text('obs-contact-info','Loading pairs…');
    api(artifact('contact-evidence-debug.json')).then(doc=>{
      if (obsKey !== key) return;
      contactRows = doc.candidates || [];
      const sorted = contactRows.map((r,i)=>({r,i})).sort((a,b)=>Number(b.r.decision==='accepted')-Number(a.r.decision==='accepted')||b.r.score-a.r.score);
      $('obs-pair').replaceChildren(...sorted.map(({r,i})=>option(String(i),`${r.a} ↔ ${r.b} · ${r.decision} (${num(r.score,2)})`)));
      $('obs-pair').disabled = !sorted.length; showContact();
    }).catch(()=>{if(obsKey===key)text('obs-contact-info','Contact debug data unavailable for this run.');});
  }
  const galleryItems = () => galleryRows.filter(r => r.group === $('report-image-group').value);
  function showGalleryImage() {
    const rows = galleryItems();
    const row = rows.find(r => r.name === $('report-image-select').value);
    const image = $('report-image-preview'), empty = $('report-image-empty');
    $('report-image-prev').disabled = !row || rows[0] === row;
    $('report-image-next').disabled = !row || rows.at(-1) === row;
    for (const id of ['report-image-download','report-image-open']) $(id).hidden = !row;
    image.hidden = true; empty.hidden = false;
    if (!row) { image.removeAttribute('src'); empty.textContent = 'No image available.'; return; }
    const url = artifact('report-images/'+encodeURIComponent(row.name));
    image.onload = () => { if(image.getAttribute('src')===url){image.hidden=false;empty.hidden=true;} };
    image.onerror = () => { if(image.getAttribute('src')===url){image.hidden=true;empty.hidden=false;empty.textContent='Image unavailable. Try Refresh or rerun the corresponding phase.';} };
    empty.textContent = 'Loading image…';
    if(image.getAttribute('src')===url) image.removeAttribute('src');
    image.src = url;
    $('report-image-open').href = url;
    $('report-image-download').href = url;
    $('report-image-download').download = row.name;
    text('report-image-note', row.note || row.name);
    $('report-image-group-zip').href = artifact('report-images/all.zip?group='+encodeURIComponent(row.group));
    $('report-image-group-zip').download = 'report-images-'+row.group.slice(0,2)+'.zip';
  }
  function selectGalleryGroup(preferred) {
    const rows = galleryItems();
    $('report-image-select').replaceChildren(...rows.map(r=>option(r.name,r.label)));
    if (rows.some(r=>r.name===preferred)) $('report-image-select').value = preferred;
    showGalleryImage();
  }
  $('report-image-group').onchange = () => selectGalleryGroup();
  $('report-image-select').onchange = showGalleryImage;
  for (const [id,delta] of [['report-image-prev',-1],['report-image-next',1]]) $(id).onclick=()=>{
    const select=$('report-image-select'); const index=select.selectedIndex+delta;
    if(index>=0&&index<select.options.length){select.selectedIndex=index;showGalleryImage();}
  };
  $('report-image-refresh').onclick = () => {galleryKey='';renderGallery(state?.completed_phases||[]);};
  $('report-gallery').ontoggle = () => { if($('report-gallery').open) renderGallery(state?.completed_phases||[]); };
  function renderGallery(completed) {
    const panel=$('report-image-panel'); panel.hidden=!job||!!selectedFile;
    if(panel.hidden||!$('report-gallery').open)return;
    const key=`${sid}/${job}/${completed.join(',')}`;
    if(key===galleryKey)return;
    galleryKey=key;const serial=++gallerySerial;
    const group=$('report-image-group').value, preferred=$('report-image-select').value;
    text('report-image-count','· Loading…');
    api(artifact('report-images')).then(doc=>{
      if(serial!==gallerySerial)return;
      galleryRows=doc.images||[];
      const groups=[...new Set(galleryRows.map(r=>r.group))].sort();
      $('report-image-group').replaceChildren(...groups.map(g=>option(g,g)));
      if(groups.includes(group))$('report-image-group').value=group;
      text('report-image-count',`· ${galleryRows.length} images`);
      for(const id of ['report-image-group-zip','report-image-all-zip'])$(id).hidden=!galleryRows.length;
      $('report-image-all-zip').href=artifact('report-images/all.zip');$('report-image-all-zip').download='report-images.zip';
      selectGalleryGroup(preferred);
    }).catch(()=>{if(serial===gallerySerial){galleryKey='';text('report-image-count','· Unavailable');}});
  }
  function render() {
    const locked = busy || active();
    for (const id of ['file','run','residual-limit','joint-lr','joint-preview','contact-threshold','contact-pixel-ratio','contact-depth-ratio','contact-guidance','gravity-strength','contact-radius','collision-weight','correspondence-weight']) $(id).disabled = locked;
    $('cancel').disabled = busy || !active();
    if ((state?.job || null) !== job) resetJob();
    const completed = state?.completed_phases || [];
    renderObservations(completed);
    renderReference(completed);
    renderGallery(completed);
    if (job && state?.options && settingsJob !== job) {
      settingsJob = job;
      $('residual-limit').value = state.options.residual_max_masks;
      $('joint-lr').value = state.options.joint_lr;
      $('joint-preview').value = state.options.joint_preview_every;
      $('contact-threshold').value = state.options.contact_evidence_threshold;
      $('contact-pixel-ratio').value = state.options.contact_pixel_ratio ?? 0.01;
      $('contact-depth-ratio').value = state.options.contact_depth_ratio ?? 0.02;
      $('collision-weight').value = state.options.collision_weight ?? 20;
      $('correspondence-weight').value = state.options.correspondence_weight ?? 0.3;
      $('gravity-strength').value = state.options.joint_gravity_guidance ?? 0.25;
      $('contact-guidance').value = state.options.joint_contact_guidance;
      $('contact-radius').value = state.options.joint_contact_radius;
    }
    const available = state?.restart_phases || [];
    const select = $('restart-phase');
    if (Array.from(select.options, o=>o.value).join(',') !== available.join(',')) {
      const old = select.value;
      select.replaceChildren(...available.map(p=>option(p,phases[p])));
      select.value = available.includes(old) ? old :
        (state?.status !== 'ready' && available.includes(state?.phase)) ? state.phase :
        available.includes('assemble') ? 'assemble' : available.at(-1) || '';
    }
    $('resume-controls').hidden = !job || active() || !available.length || !!selectedFile;
    select.disabled = locked;
    $('resume').disabled = locked || !available.length || !!selectedFile;
    text('resume-note', available.length > 0 && !available.includes('assemble') && completed.includes('initialize')
      ? 'Run cũ đã thay đổi dữ liệu đầu vào; cần chạy lại phân đoạn để khôi phục.'
      : 'Giữ các bước trước; tạo run mới, không ghi đè kết quả cũ.');
    for (const row of $('steps').children) {
      const done = completed.includes(row.dataset.phase), current = active() && state.phase === row.dataset.phase;
      row.classList.toggle('done', done); row.classList.toggle('active', current);
      row.firstChild.textContent = done ? '✓' : row.dataset.index;
    }
    $('progress').value = completed.length;
    const status = state?.status || 'idle';
    text('job-status',status.toUpperCase()); $('job-status').dataset.active = String(active());
    if (state) {
      let message = state.progress || phases[state.phase] || (status === 'empty' ? 'Sẵn sàng dựng cảnh.' : status);
      if (status === 'ready' && state.result) {
        message += state.result.quality_pass ? ' · Không có cờ kiểm tra hình học' : ' · Có vật thể cần kiểm tra';
        if (state.result.excluded_objects?.length) message += ` · ${state.result.excluded_objects.length} vật bị loại`;
      }
      text('status',message);
    }
    if (sid && !selectedFile) setImage('reference',`/static/${sid}/media.png`);
    $('download-panel').hidden = !job;
    const key = `${job}/${status === 'ready'}`;
    if (job && key !== outputKey) {
      outputKey = key;
      $('downloads').replaceChildren(link('debug-bundle.zip','Debug ZIP'),link('run.log','Run log'));
      if (state.resumed_from) {
        const previous = document.createElement('a');
        previous.className = 'file-link'; previous.textContent = 'Debug ZIP · run trước';
        previous.href = `${base()}/runs/${state.resumed_from.job}/debug-bundle.zip`;
        $('downloads').append(previous);
      }
      $('technical-downloads').replaceChildren();
      if (status === 'ready') {
        $('downloads').prepend(link('scene.glb','Download scene',true),link('assets.zip','All assets'),link('report.json','Report'));
        for (const name of ['layout.glb','sam3d.glb','watch.json','watch.glb','sequential-debug.json','timing.json']) $('technical-downloads').append(link(name));
      }
    }
    $('viewer-panel').hidden = !state?.watch_ready;
    if(state?.watch_ready) window.SceneWatch.refresh(artifact,state.watch_manifest);
  }
  function chooseFile(file) {
    if (!file || busy || active()) return;
    if (file.size > 32*1024*1024) { $('file').value = ''; error('Ảnh vượt quá 32 MiB.'); return; }
    selectedFile = file; error(''); text('file-name',file.name);
    if (objectURL) URL.revokeObjectURL(objectURL);
    objectURL = URL.createObjectURL(file); setImage('reference',objectURL); render();
  }
  $('file').onchange = () => chooseFile($('file').files[0]);
  const drop = $('drop-zone');
  drop.ondragover = e => { e.preventDefault(); if (!active() && !busy) drop.classList.add('dragover'); };
  drop.ondragleave = () => drop.classList.remove('dragover');
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove('dragover'); chooseFile(e.dataTransfer.files[0]); };
  async function action(fn) {
    if (busy) return;
    busy = true; error(''); render();
    try { await poll; await fn(); } catch (e) { error(e.message); }
    finally { busy = false; render(); }
  }
  const formOptions = () => ({mode:'auto',residual_max_masks:Number($('residual-limit').value),joint_lr:Number($('joint-lr').value),joint_preview_every:Number($('joint-preview').value),contact_evidence_threshold:Number($('contact-threshold').value),contact_pixel_ratio:Number($('contact-pixel-ratio').value),contact_depth_ratio:Number($('contact-depth-ratio').value),collision_weight:Number($('collision-weight').value),correspondence_weight:Number($('correspondence-weight').value),joint_gravity_guidance:Number($('gravity-strength').value),joint_contact_guidance:Number($('contact-guidance').value),joint_contact_radius:Number($('contact-radius').value)});
  $('resume').onclick = () => {
    if (active() || selectedFile || !sid || !$('run-form').reportValidity()) return;
    action(async () => {
      state = await api(base()+'/resume',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({phase:$('restart-phase').value,source_job:job,options:formOptions()})});
    });
  };
  $('run-form').onsubmit = e => {
    e.preventDefault(); if (active()) return;
    action(async () => {
      if (selectedFile) {
        const form = new FormData(); form.append('file',selectedFile);
        const scene = await api('/api/scenes',{method:'POST',body:form});
        sid = scene.id; state = null; resetJob(); history.replaceState(null,'',`/assembly/${sid}`);
        selectedFile = null; $('file').value = ''; text('file-name','Ảnh đã lưu');
        setImage('reference',`/static/${sid}/media.png`);
        if (objectURL) URL.revokeObjectURL(objectURL); objectURL = null;
      }
      if (!sid) throw new Error('Chọn ảnh trước khi dựng cảnh.');
      state = await api(base()+'/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(formOptions())});
    });
  };
  $('cancel').onclick = () => action(async () => { state = await api(base()+'/cancel',{method:'POST'}); });
  function option(value,label) { return new Option(label,value); }
  async function refresh() {
    if (!sid || busy || poll) return;
    poll = (async () => {
      try { state = await api(base()); render(); if (state.error) error(state.error); }
      catch(e) { error(e.message); return; }

    })();
    try { await poll; } finally { poll = null; }
  }
  const disposeViewer = () => window.SceneWatch.dispose();
  $('open-viewer').onclick=()=>window.SceneWatch.open(artifact);
  window.addEventListener('pagehide',disposeViewer);
  for (const [i,[key,label]] of Object.entries(Object.entries(phases))) {
    const row=document.createElement('li'),number=document.createElement('b');row.className='step';row.dataset.phase=key;row.dataset.index=String(Number(i)+1);number.textContent=row.dataset.index;row.append(number,document.createTextNode(label));$('steps').append(row);
  }
  render();
  async function tick(){await refresh();setTimeout(tick,1000);} tick();
})();
