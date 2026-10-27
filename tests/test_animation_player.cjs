// Validate generated player JavaScript and controls without a browser or network.
// This checks runtime behavior, not browser rendering.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const folder = path.join(__dirname, '..', 'outputs', 'linear_motor');
for (const filename of ['resonance_animation.html','harmonics_animation.html','earthquake_animation.html']) {
  const html = fs.readFileSync(path.join(folder,filename),'utf8');
  assert(!/<script[^>]*src=/i.test(html), 'Player must not load remote JavaScript');
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  let draws = 0;
  const canvasContext = new Proxy({}, {
    get(target, key) {
      if (key in target) return target[key];
      return (...args) => {
        for (const value of args) if (typeof value === 'number') assert(Number.isFinite(value));
        draws++;
      };
    },
    set(target, key, value) {target[key] = value; return true;},
  });
  const elements = {};
  for (const id of ['scene','trace','scrub','play','speed','reset','readout']) {
    elements[id] = {style:{}, clientWidth:500, clientHeight:310, width:0,height:0,
                    value:id === 'speed' ? '0.1' : '0', textContent:'',
                    getContext:()=>canvasContext};
  }
  let callback;
  const context = vm.createContext({
    document:{getElementById:id=>{assert(id in elements);return elements[id];}},
    window:{addEventListener:()=>{}}, devicePixelRatio:1,
    requestAnimationFrame:fn=>{callback=fn;},
  });
  vm.runInContext(script,context,{timeout:2000});
  assert(draws>100,'Initial canvases must draw');
  assert(elements.readout.textContent.includes('t = 0.000 s'));
  const initial = elements.readout.textContent;
  elements.play.onclick();
  assert.equal(elements.play.textContent,'Pause');
  callback(0); callback(1000);
  assert.notEqual(elements.readout.textContent,initial,'Playback must advance the physical state');
  assert(elements.readout.textContent.includes('t = 0.100 s'));
  elements.play.onclick();
  assert.equal(elements.play.textContent,'Play');
  elements.scrub.value='5000'; elements.scrub.oninput();
  assert(!elements.readout.textContent.includes('NaN'));
  assert.equal(Number(elements.scrub.value),5000);
  elements.reset.onclick();
  assert(elements.readout.textContent.includes('t = 0.000 s'));
  // Canvas should work at narrow and wide widths without invalid coordinates.
  for(const width of [320,900]) {
    elements.scene.clientWidth=width;elements.trace.clientWidth=width;
    vm.runInContext('draw()',context,{timeout:2000});
  }
  console.log('PASS',filename,': playback, pause, scrub, reset, finite canvas geometry');
}
