const {chromium}=require('playwright'),http=require('http'),fs=require('fs'),path=require('path');
const ty={'.js':'text/javascript','.html':'text/html','.json':'application/json'};
const srv=http.createServer((q,r)=>{const f=path.join(__dirname,decodeURI(q.url.split('?')[0]));if(!f.startsWith(__dirname)||!fs.existsSync(f)){r.writeHead(404);return r.end()}r.writeHead(200,{'content-type':ty[path.extname(f)]||'application/octet-stream'});fs.createReadStream(f).pipe(r)}).listen(0,'127.0.0.1',async()=>{
 const b=await chromium.launch({args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']}),p=await b.newPage({viewport:{width:1280,height:720}});p.on('console',m=>console.log('page:',m.text()));p.on('pageerror',e=>console.log('ERR',e.message));
 await p.goto(`http://127.0.0.1:${srv.address().port}/page.html`);await p.waitForFunction('window.ready',null,{timeout:30000});console.log('dur',await p.evaluate('dur'));
 const jobs=JSON.parse(fs.readFileSync(process.argv[2])),out=process.argv[3];fs.mkdirSync(out,{recursive:true});const t0=Date.now();
 for(let i=0;i<jobs.length;i++){const d=await p.evaluate(j=>{draw(...j);return document.querySelector('canvas').toDataURL('image/jpeg',.93)},jobs[i]);fs.writeFileSync(path.join(out,String(i).padStart(4,'0')+'.jpg'),Buffer.from(d.split(',')[1],'base64'))}
 console.log(jobs.length,'frames',(Date.now()-t0)/1000,'s');await b.close();srv.close()});
