// Run the actual viewer script with a minimal document, offline.
const vm = require('node:vm'), fs = require('node:fs'), assert = require('node:assert/strict');
const html = fs.readFileSync(process.argv[2] || 'ribbon-demo.html', 'utf8');
function node() {
  return {children:[],attrs:{},checked:true,value:'',textContent:'',
    appendChild(c){this.children.push(c)},replaceChildren(){this.children=[]},
    setAttribute(k,v){this.attrs[k]=v}};
}
const ids = new Map(Array.from(html.matchAll(/ id="(\w+)"/g), m=>[m[1],node()]));
const get = id=>ids.get(id);
get('plane').value='2';
const document = {getElementById:get,createElement:node,createElementNS:node};
const ctx = vm.createContext({document});
vm.runInContext(html.split('<script>')[1].split('</script>')[0],ctx);
const cases = vm.runInContext('data.cases',ctx);
for (const [j,c] of cases.entries()) {
  get('pages').value=String(j); get('pages').onchange();
  assert.ok(get('headline').textContent);
  if(c.ct)assert.ok(get('map').children.some(n=>n.attrs.href===c.ct.uri));
  if(c.before)assert.equal(get('prevToggle').hidden,false);
  const before=get('map').attrs.viewBox;
  get('zoom').onclick();
  assert.notEqual(get('map').attrs.viewBox,before);
  for(const p of ['-1','0','1','2','3','4']){
    get('plane').value=p;get('plane').oninput();
    for(const x of ['0',String(c.path.length-1)]){
      get('progress').value=x;get('progress').oninput();
      assert.ok(!/NaN|undefined/.test(get('map').attrs.viewBox+get('pos').textContent));
    }
    assert.ok(get('map').children.length>=3);
  }
  for(let i=0;i<c.groups.length;i++){
    get('group').value=String(i);get('group').onchange();
    if(c.group_sources)assert.ok(get('size').textContent.includes('possible source row'));
    if(vm.runInContext('data.kind',ctx)==='review' && (c.source==='track'||c.passes)){
      assert.ok(get('cmd').textContent.includes('--match '+c.stamp));
    } else assert.equal(get('cmd').textContent,'');
  }
  if(c.flanks?.length){
    get('flanks').checked=true;get('flanks').oninput();
    const full=get('map').children.length;
    get('flanks').checked=false;get('flanks').oninput();
    assert.equal(full-get('map').children.length,c.flanks.length);
    get('flanks').checked=true;
  }
  for(const layer of ['track','mesh','ribbon','measure','before','scan']){
    get(layer).checked=false; get(layer).oninput();get(layer).checked=true;
  }
}
console.log('Verified',cases.length,'case(s), all planes, layers, zoom, cursor and review groups.');
