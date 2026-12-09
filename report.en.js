'use strict';
const one = (selector, base = document) => base.querySelector(selector);
const all = (selector, base = document) => Array.from(base.querySelectorAll(selector));
function element(tag, text, attributes = {}) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  return node;
}
function selected(buttons, index) {
  buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
}
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const smallScreen = matchMedia('(max-width: 700px) and (orientation: portrait)');
const cover = one('#cover');
const videos = all('.shot video', cover);
const covers = [
  {title:'Pitcher', caption:'Pitcher · Sharpa Hand · RGB-only input', focus:[[0,.65,.75,.74,.62],[1.8,.65,.67,.70,.57],[3,.60,.69,.55,.50],[4.98,.57,.63,.43,.42]]},
  {title:'Mug', caption:'Mug · Wuji Hand 2.1 · RGB-only input', focus:[[0,.68,.67,.79,.48],[1.8,.56,.66,.78,.36],[2.8,.56,.70,.43,.61],[4.98,.52,.68,.39,.69]]},
  {title:'Cylinder', caption:'Cylinder · HOT3D 003521 · RGB-only input', focus:[[0,.56,.61,.53,.60],[3.25,.52,.62,.56,.60],[4.98,.48,.65,.63,.75]]}
];
function framing(keys, time) {
  let i = 1;
  while (i < keys.length - 1 && time > keys[i][0]) i++;
  const from = keys[i-1], to = keys[i];
  const fraction = Math.max(0, Math.min(1,(time-from[0])/(to[0]-from[0])));
  const at = n => from[n] + fraction * (to[n] - from[n]);
  return [[at(1),at(2)],[at(3),at(4)]];
}
let page = '', current = 0, paused = reduced.matches;
function coverButton() {
  const stopped = videos[current].paused;
  one('#pause').textContent = stopped ? '▶' : 'Ⅱ';
  one('#pause').setAttribute('aria-label',stopped ? 'Play showcase film' : 'Pause showcase film');
}
function syncCover() {
  videos.forEach((v,i) => {
    if (i !== current || page !== 'cover' || document.hidden || paused) v.pause();
    else {
      if (v.ended) v.currentTime = 0;
      v.play().catch(coverButton);
    }
  });
  coverButton();
}
function showCover(index, reset = true) {
  current = (index + covers.length) % covers.length;
  one('#reel').style.transform = 'translateX(-' + current * 100 + '%)';
  one('.cover-title h1').textContent = covers[current].title;
  one('#cover-caption').textContent = covers[current].caption;
  selected(all('#marks button'),current);
  if (reset) videos[current].currentTime = 0;
  syncCover();
}
covers.forEach((film,i) => {
  const v = videos[i];
  const mark = element('button','',{class:'mark','aria-label':'Play '+film.title});
  mark.addEventListener('click',() => showCover(i));
  one('#marks').append(mark);
  attachPairedSurface(v,one('canvas',v.parentElement),{
    split:3/7, stacked:() => smallScreen.matches, centers:t => framing(film.focus,t), posterTime:1.8
  });
  v.addEventListener('ended',() => {
    if (i === current && page === 'cover' && !paused && !document.hidden) showCover(i+1);
  });
  v.addEventListener('playing',coverButton);
  v.addEventListener('pause',coverButton);
});
one('#pause').onclick = () => {paused = !videos[current].paused; syncCover()};
cover.addEventListener('keydown',e => {
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    showCover(current + (e.key === 'ArrowRight' ? 1 : -1));
  }
});
// Horizontal swipes change film; vertical gestures always belong to the document.
let touchStart;
const reel = one('#reel');
reel.addEventListener('touchstart',e => {const t = e.changedTouches[0]; touchStart = [t.clientX,t.clientY]}, {passive:true});
reel.addEventListener('touchend',e => {
  if (!touchStart) return;
  const t = e.changedTouches[0], dx = t.clientX-touchStart[0], dy=t.clientY-touchStart[1];
  if (Math.abs(dx)>55 && Math.abs(dx)>1.5*Math.abs(dy)) showCover(current+(dx<0?1:-1));
  touchStart = null;
},{passive:true});
reel.addEventListener('touchcancel',() => {touchStart = null},{passive:true});

const methodTabs = all('#method-tabs button');
function drawArrows() {
  const flow = one('.method-body:not([hidden]) .flow');
  const bounds = flow.getBoundingClientRect(), svg = one('svg',flow);
  if (!bounds.width || !bounds.height) return;
  const mobile = matchMedia('(max-width: 700px)').matches;
  const tip = flow.classList.contains('loop')?'runtime-arrow':'pipeline-arrow';
  svg.setAttribute('viewBox','0 0 '+bounds.width+' '+bounds.height);
  svg.innerHTML = '<defs><marker id="'+tip+'" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M1 1L7 4L1 7" fill="none" stroke="currentColor"/></marker></defs>';
  const boxes = all('.flow-col',flow).map(column => all('.node',column).map(node => {
    const r = node.getBoundingClientRect();
    return {l:r.left-bounds.left,r:r.right-bounds.left,t:r.top-bounds.top,b:r.bottom-bounds.top,x:r.left-bounds.left+r.width/2,y:r.top-bounds.top+r.height/2};
  }));
  function path(d,loop=false) {
    const p = document.createElementNS(svg.namespaceURI,'path');
    p.setAttribute('d',d); p.setAttribute('class',loop?'return-line':'flow-line');
    p.setAttribute('marker-end','url(#'+tip+')'); svg.append(p);
  }
  for(let col=0;col<boxes.length-1;col++) {
    for(const a of boxes[col]) for(const b of boxes[col+1]) {
      if(mobile){const y=(a.b+b.t)/2;path('M'+a.x+' '+a.b+' C'+a.x+' '+y+' '+b.x+' '+y+' '+b.x+' '+(b.t-2))}
      else{const x=(a.r+b.l)/2;path('M'+a.r+' '+a.y+' C'+x+' '+a.y+' '+x+' '+b.y+' '+(b.l-2)+' '+b.y)}
    }
  }
  if(flow.classList.contains('loop')){
    const a=boxes.at(-1)[0], b=boxes[0][0];
    if(mobile)path('M'+a.r+' '+a.y+' H'+(bounds.width-4)+' V'+b.y+' H'+(b.r+2),true);
    else {
      const returnY = Math.min(bounds.height - 8, Math.max(a.b, b.b) + 23);
      path('M'+a.x+' '+a.b+' V'+returnY+' H'+b.x+' V'+(b.b+2),true);
    }
  }
}
methodTabs.forEach((b,i)=>b.onclick=()=>{
  selected(methodTabs,i);one('#pipeline-view').hidden=i!==0;one('#runtime-view').hidden=i!==1;
  requestAnimationFrame(drawArrows);
});
const graphSize = new ResizeObserver(drawArrows);all('.flow').forEach(n=>graphSize.observe(n));
document.fonts.ready.then(drawArrows);

const dialog=one('#view-dialog'), groups=['context','manipulation','contact_detail'], times=['3.06','6.07','6.07'];
function camera(group,angle=0) {
  const name=groups[group];one('#rgb').src='visuals/rgb-'+name+'.jpg';one('#sim').src='visuals/'+name+'-'+angle+'.jpg';
  one('#rgb-time').textContent='Source · '+times[group]+' s';one('#sim-time').textContent='Simulation · '+times[group]+' s · View '+(angle+1);
  selected(all('#view-tabs button'),group);const strip=one('#thumbs');strip.replaceChildren();
  for(let i=0;i<5;i++){
    const b=element('button','',{'aria-label':'View camera '+(i+1),'aria-pressed':String(i===angle)});
    b.append(element('img','',{src:'visuals/'+name+'-'+i+'.jpg',alt:''}),element('span','View '+(i+1)));
    b.onclick=()=>camera(group,i);strip.append(b);
  }
}
all('#view-tabs button').forEach((b,i)=>b.onclick=()=>camera(i));
one('#view-open').onclick=()=>{camera(0);dialog.showModal()};one('#close-dialog').onclick=()=>dialog.close();

function clockLabel(time) {
  const seconds = Math.floor(Math.max(0,time)||0);
  return Math.floor(seconds/60)+':'+String(seconds%60).padStart(2,'0');
}
function theater(player) {
  const actual=document.fullscreenElement || document.webkitFullscreenElement;
  if(actual) {
    const end = document.exitFullscreen || document.webkitExitFullscreen;
    if(end)end.call(document);
    return;
  }
  if(player.classList.contains('expanded')) {player.classList.remove('expanded');return}
  const enter=player.requestFullscreen || player.webkitRequestFullscreen;
  if(!enter){player.classList.add('expanded');return}
  try{Promise.resolve(enter.call(player)).catch(()=>player.classList.add('expanded'))}
  catch{player.classList.add('expanded')}
}
document.addEventListener('keydown',e=>{if(e.key==='Escape')one('.player.expanded')?.classList.remove('expanded')});
let playingDemo=null, demoInteracted=false;
function buildCase(row) {
  const card=element('article','',{class:'case','data-category':row.cat,'data-case':row.id});
  const bar=element('div','',{class:'casebar'});bar.append(element('span',row.cat),element('span',row.id+' · '+row.duration.toFixed(1)+' s'));
  const player=element('div','',{class:'player'});
  const ratio=row.size[0]/row.size[1];player.style.setProperty('--film-ratio',ratio);player.style.setProperty('--stack-ratio',ratio/4);
  const stage=element('div','',{class:'player-stage'});
  const video=element('video','',{controls:'',playsinline:'',preload:'none',poster:'posters/'+row.id+'.jpg',src:'media/'+row.id+'.mp4','aria-label':row.title+', source and physical replay'});
  video.muted=true;
  const canvas=element('canvas','',{'aria-hidden':'true'});stage.append(video,canvas);player.append(stage);
  const transport=element('div','',{class:'transport',role:'group','aria-label':'Playback controls'});
  const toggle=element('button','▶',{'aria-label':'Play '+row.title});
  const seek=element('input','',{type:'range',min:0,max:row.duration,step:0.01,value:0,'aria-label':'Seek video'});
  const time=element('output','0:00 / '+clockLabel(row.duration),{'aria-live':'off'});
  const full=element('button','Fullscreen',{'aria-label':'Fullscreen playback '+row.title});
  transport.append(toggle,seek,time,full);player.append(transport);
  const info=element('div','',{class:'caseinfo'});const numbers=element('div','',{class:'numbers'});
  row.metrics.forEach((v,i)=>{
    const s=element('span',['F-5 ','F-10 ','CD '][i]);s.append(element('b',i<2?v.toFixed(2)+'%':v.toFixed(3)));numbers.append(s);
  });
  info.append(element('h4',row.title),element('p',row.desc),numbers);card.append(bar,player,info);one('#films').append(card);
  const painted=attachPairedSurface(video,canvas,{split:.5,stacked:()=>smallScreen.matches,centers:()=>[[.5,.5],[.5,.5]],posterTime:0});
  if(painted){video.controls=false;player.classList.add('enhanced')}
  else transport.hidden=true;
  function toggleVideo() {demoInteracted=true;if(video.paused)video.play().catch(()=>{});else video.pause()}
  toggle.onclick=toggleVideo;
  if(painted)stage.onclick=toggleVideo;
  full.onclick=()=>theater(player);
  let pendingSeek=null;
  seek.oninput=()=>{
    demoInteracted=true;const requested=Number(seek.value);
    if(video.readyState>=1)video.currentTime=requested;
    else{pendingSeek=requested;if(video.preload!=='metadata'){video.preload='metadata';video.load()}}
  };
  function status() {
    const duration=Number.isFinite(video.duration)?video.duration:row.duration;
    seek.max=duration;seek.value=video.currentTime;time.value=clockLabel(video.currentTime)+' / '+clockLabel(duration);
    seek.setAttribute('aria-valuetext',time.value);toggle.textContent=video.paused?'▶':'Ⅱ';
    toggle.setAttribute('aria-label',(video.paused?'Play ':'Pause ')+row.title);
  }
  video.addEventListener('loadedmetadata',()=>{if(pendingSeek!==null){video.currentTime=pendingSeek;pendingSeek=null}status()});
  for(const ev of ['play','pause','timeupdate','seeked','ended'])video.addEventListener(ev,status);
  video.addEventListener('play',()=>{
    if(playingDemo&&playingDemo!==video)playingDemo.pause();
    playingDemo=video;videos.forEach(v=>v.pause());
  });
  return {card,video,stage};
}
const cards=REPORT.cases.map(buildCase);
const filters=one('#filters');
['All','Containers','Storage','Mechanisms','Laboratory','Tabletop'].forEach((category,i)=>{
  const b=element('button',category,{'aria-pressed':String(i===0)});
  b.onclick=()=>{
    selected(all('button',filters),i);
    let count=0;
    for(const {card,video} of cards){
      card.hidden=category!=='All'&&card.dataset.category!==category;
      if(card.hidden)video.pause();else count++;
    }
    one('.gallery-head .counter[aria-live]').textContent=count+' / '+cards.length;
  };
  filters.append(b);
});
const inView=new IntersectionObserver(entries=>{
  for(const entry of entries) {
    const video=one('video',entry.target);
    if(!entry.isIntersecting && !entry.target.closest(':fullscreen, .expanded'))video.pause();
  }
},{threshold:0});
cards.forEach(({stage})=>inView.observe(stage));
// The cover is automatic. The first demo starts only once its picture is actually visible.
const autoDemo=new IntersectionObserver(([entry])=>{
  if(!entry.isIntersecting||entry.intersectionRatio<.65||document.hidden)return;
  if(!demoInteracted&&!reduced.matches)cards[0].video.play().catch(()=>{});
  autoDemo.disconnect();
},{threshold:.65});
autoDemo.observe(cards[0].stage);

const sections = all('main > section');
const chapterNav = one('.page-nav');
const chapterLinks = all('a', chapterNav);
const scrollCue = one('.scroll-cue');

function updateSection() {
  // The cover can still occupy part of the screen after the reading position has changed.
  const pastCover = cover.getBoundingClientRect().bottom <= 1;
  document.documentElement.dataset.rodexCover = cover.getBoundingClientRect().bottom > 72 ? 'on' : 'off';
  if (pastCover !== chapterNav.classList.contains('is-visible')) {
    if (!pastCover && chapterNav.contains(document.activeElement)) {
      scrollCue.focus({preventScroll: true});
    }
    chapterNav.inert = !pastCover;
    chapterNav.classList.toggle('is-visible', pastCover);
    if (pastCover) chapterNav.removeAttribute('aria-hidden');
    else chapterNav.setAttribute('aria-hidden', 'true');
  }
  const readingLine = window.innerHeight * .5;
  const index = sections.findIndex(section => {
    const bounds = section.getBoundingClientRect();
    return bounds.top <= readingLine && bounds.bottom > readingLine;
  });
  if (index < 0 || sections[index].id === page) return;
  page = sections[index].id;
  chapterNav.style.setProperty('--active-index', index);
  chapterLinks.forEach(link => {
    if (link.hash === '#' + page) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  if (page === 'method') requestAnimationFrame(drawArrows);
  syncCover();
}
let scrollFrame=false;
function onViewportChange(){
  if(scrollFrame)return;
  scrollFrame=true;requestAnimationFrame(()=>{scrollFrame=false;updateSection()});
}
window.addEventListener('scroll',onViewportChange,{passive:true});
window.addEventListener('resize',onViewportChange);
window.addEventListener('pageshow',onViewportChange);
window.addEventListener('hashchange',onViewportChange);
document.addEventListener('visibilitychange',()=>{if(document.hidden)playingDemo?.pause();syncCover()});
showCover(0,false);updateSection();


const langSwitch = document.querySelector('[data-language-switch]');
if(langSwitch) langSwitch.addEventListener('click', () => { if(location.hash) langSwitch.href = langSwitch.href.split('#')[0] + location.hash; });
