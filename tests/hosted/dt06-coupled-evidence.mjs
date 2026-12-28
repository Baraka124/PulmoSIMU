import {ensemble} from '../../experimental/anatomy/dt06-coupled.mjs';
console.log(JSON.stringify([...[2317,2346,2375].map(seed=>ensemble(seed)),ensemble(2317,undefined,.002,1)],null,2));
