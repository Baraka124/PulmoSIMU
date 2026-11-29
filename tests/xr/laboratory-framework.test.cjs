const test=require("node:test"),assert=require("node:assert/strict"),L=require("../../experimental/xr/laboratory-framework.json");
const inside=(p,b,m=0)=>p[0]>=b.x[0]+m&&p[0]<=b.x[1]-m&&p[2]>=b.z[0]+m&&p[2]<=b.z[1]-m;
test("five named functional zones, metric floor and valid station centers",()=>{
 assert.equal(L.spaces.length,5);assert.equal(new Set(L.spaces.map(s=>s.id)).size,5);
 assert.equal(L.frame.floorY,0);assert.equal(L.frame.scale,1);
 for(const s of L.spaces){for(const p of s.stations||[s.station])assert.ok(p.position[1]===0&&inside(p.position,s.bounds,L.clearanceM));}
});
test("rooms do not overlap and portals align with shared circulation boundary",()=>{
 for(let i=0;i<L.spaces.length;i++)for(let j=i+1;j<L.spaces.length;j++){const a=L.spaces[i].bounds,b=L.spaces[j].bounds;assert.ok(Math.min(a.x[1],b.x[1])-Math.max(a.x[0],b.x[0])<=0||Math.min(a.z[1],b.z[1])-Math.max(a.z[0],b.z[0])<=0);}
 const hub=L.spaces.find(s=>s.id==="hub");for(const s of L.spaces.filter(s=>s.portal)){const p=s.portal.center;assert.ok(inside(p,hub.bounds)&&inside(p,s.bounds));assert.ok(p[0]-L.portalWidthM/2>s.bounds.x[0]+L.clearanceM&&p[0]+L.portalWidthM/2<s.bounds.x[1]-L.clearanceM);}
});
test("all nodes reachable and navigation segments remain inside floor or portal",()=>{
 const n=new Map(L.navigation.nodes.map(n=>[n.id,n.position])),adj=new Map([...n.keys()].map(k=>[k,[]]));
 for(const [a,b] of L.navigation.edges){assert.ok(n.has(a)&&n.has(b));adj.get(a).push(b);adj.get(b).push(a);const u=n.get(a),v=n.get(b);for(let i=0;i<=200;i++){const p=u.map((x,k)=>x+(v[k]-x)*i/200);assert.ok(L.spaces.some(s=>inside(p,s.bounds)));}}
 const seen=new Set([L.entry]),stack=[L.entry];while(stack.length){for(const k of adj.get(stack.pop()))if(!seen.has(k)){seen.add(k);stack.push(k);}}assert.equal(seen.size,n.size);
});
