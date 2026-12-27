import {evidence} from "../../experimental/anatomy/dt06-structure.mjs";
const d=evidence();
// Keep full lobe records, one line per generated seed for reproducibility.
const {results,...metadata}=d;
process.stdout.write(JSON.stringify(metadata,null,2).slice(0,-2)+',\n  "results": [\n'+results.map(x=>"    "+JSON.stringify(x)).join(",\n")+"\n  ]\n}\n");
