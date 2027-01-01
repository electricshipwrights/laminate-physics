(function(){var o=Object.create,c=Object.defineProperty,n=Object.getOwnPropertyDescriptor,r=Object.getOwnPropertyNames,i=Object.getPrototypeOf,a=Object.prototype.hasOwnProperty,e=(e,t)=>()=>(t||(e((t={exports:{}}).exports,t,t.exports),e=null),t.exports),s=(e,t,i,o)=>{if(t&&typeof t==`object`||typeof t==`function`)for(let s of r(t))!a.call(e,s)&&s!==i&&(o=n(t,s),c(e,s,{get:o&&o.get&&!o.configurable?o.get:()=>t[s],enumerable:!o||o.enumerable}));return e},t=(e,t,n)=>(n=e==null?{}:o(i(e)),s(t||!e||!e.__esModule||!a.call(e,`default`)?c(n,`default`,{value:e,enumerable:!0}):n,e));
/**
* @license
* Copyright 2019 Google LLC
* SPDX-License-Identifier: Apache-2.0
*/
let l=Symbol(`Comlink.proxy`),u=Symbol(`Comlink.endpoint`),d=Symbol(`Comlink.releaseProxy`),f=Symbol(`Comlink.finalizer`),p=Symbol(`Comlink.thrown`),m=e=>typeof e==`object`&&!!e||typeof e==`function`,h=/* @__PURE__ */ new Map([[`proxy`,{canHandle:e=>m(e)&&e[l],serialize(e){let{port1:t,port2:n}=new MessageChannel;return _(e,t),[n,[n]]},deserialize(e){return e.start(),b(e)}}],[`throw`,{canHandle:e=>m(e)&&p in e,serialize({value:e}){let t;return t=e instanceof Error?{isError:!0,value:{message:e.message,name:e.name,stack:e.stack}}:{isError:!1,value:e},[t,[]]},deserialize(e){throw e.isError?Object.assign(Error(e.value.message),e.value):e.value}}]]);function g(e,t){for(let n of e)if(t===n||n===`*`||n instanceof RegExp&&n.test(t))return!0;return!1}function _(e,t=globalThis,n=[`*`]){t.addEventListener(`message`,function r(i){if(!i||!i.data)return;if(!g(n,i.origin)){console.warn(`Invalid origin '${i.origin}' for comlink proxy`);return}let{id:a,type:o,path:s}=Object.assign({path:[]},i.data),c=(i.data.argumentList||[]).map(N),l;try{let t=s.slice(0,-1).reduce((e,t)=>e[t],e),n=s.reduce((e,t)=>e[t],e);switch(o){case`GET`:l=n;break;case`SET`:t[s.slice(-1)[0]]=N(i.data.value),l=!0;break;case`APPLY`:l=n.apply(t,c);break;case`CONSTRUCT`:l=j(new n(...c));break;case`ENDPOINT`:{let{port1:t,port2:n}=new MessageChannel;_(e,n),l=A(t,[t])}break;case`RELEASE`:l=void 0;break;default:return}}catch(e){l={value:e,[p]:0}}Promise.resolve(l).catch(e=>({value:e,[p]:0})).then(n=>{let[i,s]=M(n);t.postMessage(Object.assign(Object.assign({},i),{id:a}),s),o===`RELEASE`&&(t.removeEventListener(`message`,r),y(t),f in e&&typeof e[f]==`function`&&e[f]())}).catch(e=>{let[n,r]=M({value:/* @__PURE__ */ TypeError(`Unserializable return value`),[p]:0});t.postMessage(Object.assign(Object.assign({},n),{id:a}),r)})}),t.start&&t.start()}function v(e){return e.constructor.name===`MessagePort`}function y(e){v(e)&&e.close()}function b(e,t){let n=/* @__PURE__ */ new Map;return e.addEventListener(`message`,function(e){let{data:t}=e;if(!t||!t.id)return;let r=n.get(t.id);if(r)try{r(t)}finally{n.delete(t.id)}}),D(e,n,[],t)}function x(e){if(e)throw Error(`Proxy has been released and is not useable`)}function S(e){return P(e,/* @__PURE__ */ new Map,{type:`RELEASE`}).then(()=>{y(e)})}let C=/* @__PURE__ */ new WeakMap,w=`FinalizationRegistry`in globalThis&&new FinalizationRegistry(e=>{let t=(C.get(e)||0)-1;C.set(e,t),t===0&&S(e)});function T(e,t){let n=(C.get(t)||0)+1;C.set(t,n),w&&w.register(e,t,e)}function E(e){w&&w.unregister(e)}function D(e,t,n=[],r=function(){}){let i=!1,a=new Proxy(r,{get(r,o){if(x(i),o===d)return()=>{E(a),S(e),t.clear(),i=!0};if(o===`then`){if(n.length===0)return{then:()=>a};let r=P(e,t,{type:`GET`,path:n.map(e=>e.toString())}).then(N);return r.then.bind(r)}return D(e,t,[...n,o])},set(r,a,o){x(i);let[s,c]=M(o);return P(e,t,{type:`SET`,path:[...n,a].map(e=>e.toString()),value:s},c).then(N)},apply(r,a,o){x(i);let s=n[n.length-1];if(s===u)return P(e,t,{type:`ENDPOINT`}).then(N);if(s===`bind`)return D(e,t,n.slice(0,-1));let[c,l]=O(o);return P(e,t,{type:`APPLY`,path:n.map(e=>e.toString()),argumentList:c},l).then(N)},construct(r,a){x(i);let[o,s]=O(a);return P(e,t,{type:`CONSTRUCT`,path:n.map(e=>e.toString()),argumentList:o},s).then(N)}});return T(a,e),a}function ee(e){return Array.prototype.concat.apply([],e)}function O(e){let t=e.map(M);return[t.map(e=>e[0]),ee(t.map(e=>e[1]))]}let k=/* @__PURE__ */ new WeakMap;function A(e,t){return k.set(e,t),e}function j(e){return Object.assign(e,{[l]:!0})}function M(e){for(let[t,n]of h)if(n.canHandle(e)){let[r,i]=n.serialize(e);return[{type:`HANDLER`,name:t,value:r},i]}return[{type:`RAW`,value:e},k.get(e)||[]]}function N(e){switch(e.type){case`HANDLER`:return h.get(e.name).deserialize(e.value);case`RAW`:return e.value}}function P(e,t,n,r){return new Promise(i=>{let a=te();t.set(a,i),e.start&&e.start(),e.postMessage(Object.assign({id:a},n),r)})}function te(){return[,,,,].fill(0).map(()=>Math.floor(Math.random()*(2**53-1)).toString(16)).join(`-`)}var F=/* @__PURE__ */ t((/* @__PURE__ */ e(((e,t)=>{(e=>{"use strict";var t=Object.defineProperty,n=Object.getOwnPropertyDescriptor,r=Object.getOwnPropertyNames,i=Object.prototype.hasOwnProperty,a=(e,n)=>{for(var r in n)t(e,r,{get:n[r],enumerable:!0})},o=(e,a,o,s)=>{if(a&&typeof a==`object`||typeof a==`function`)for(let c of r(a))!i.call(e,c)&&c!==o&&t(e,c,{get:()=>a[c],enumerable:!(s=n(a,c))||s.enumerable});return e},s=(e,t,n)=>new Promise((r,i)=>{var a=e=>{try{s(n.next(e))}catch(e){i(e)}},o=e=>{try{s(n.throw(e))}catch(e){i(e)}},s=e=>e.done?r(e.value):Promise.resolve(e.value).then(a,o);s((n=n.apply(e,t)).next())}),c={};a(c,{analyzeMetafile:()=>nt,analyzeMetafileSync:()=>at,build:()=>ue,buildSync:()=>rt,context:()=>de,default:()=>tn,formatMessages:()=>tt,formatMessagesSync:()=>$,initialize:()=>dt,stop:()=>ot,transform:()=>et,transformSync:()=>it,version:()=>le}),e.exports=(e=>o(t({},`__esModule`,{value:!0}),e))(c);function l(e){let t=e=>{if(e===null)n.write8(0);else if(typeof e==`boolean`)n.write8(1),n.write8(+e);else if(typeof e==`number`)n.write8(2),n.write32(e|0);else if(typeof e==`string`)n.write8(3),n.write(d(e));else if(e instanceof Uint8Array)n.write8(4),n.write(e);else if(e instanceof Array){n.write8(5),n.write32(e.length);for(let n of e)t(n)}else{let r=Object.keys(e);n.write8(6),n.write32(r.length);for(let i of r)n.write(d(i)),t(e[i])}},n=new u;return n.write32(0),n.write32(e.id<<1|!e.isRequest),t(e.value),h(n.buf,n.len-4,0),n.buf.subarray(0,n.len)}var u=class{constructor(e=/* @__PURE__ */ new Uint8Array(1024)){this.buf=e,this.len=0,this.ptr=0}_write(e){if(this.len+e>this.buf.length){let t=new Uint8Array((this.len+e)*2);t.set(this.buf),this.buf=t}return this.len+=e,this.len-e}write8(e){let t=this._write(1);this.buf[t]=e}write32(e){let t=this._write(4);h(this.buf,e,t)}write(e){let t=this._write(4+e.length);h(this.buf,e.length,t),this.buf.set(e,t+4)}_read(e){if(this.ptr+e>this.buf.length)throw Error(`Invalid packet`);return this.ptr+=e,this.ptr-e}read8(){return this.buf[this._read(1)]}read32(){return m(this.buf,this._read(4))}read(){let e=this.read32(),t=new Uint8Array(e),n=this._read(t.length);return t.set(this.buf.subarray(n,n+e)),t}},d,f,p;if(typeof TextEncoder<`u`&&typeof TextDecoder<`u`){let e=new TextEncoder,t=new TextDecoder;d=t=>e.encode(t),f=e=>t.decode(e),p=`new TextEncoder().encode("")`}else if(typeof Buffer<`u`)d=e=>Buffer.from(e),f=e=>{let{buffer:t,byteOffset:n,byteLength:r}=e;return Buffer.from(t,n,r).toString()},p=`Buffer.from("")`;else throw Error(`No UTF-8 codec found`);if(!(d(``)instanceof Uint8Array))throw Error(`Invariant violation: "${p} instanceof Uint8Array" is incorrectly false

This indicates that your JavaScript environment is broken. You cannot use
esbuild in this environment because esbuild relies on this invariant. This
is not a problem with esbuild. You need to fix your environment instead.
`);function m(e,t){return(e[t++]|e[t++]<<8|e[t++]<<16|e[t++]<<24)>>>0}function h(e,t,n){e[n++]=t,e[n++]=t>>8,e[n++]=t>>16,e[n++]=t>>24}var g=String.fromCharCode;function _(e,t,n){let r=e[t],i=1,a=0;for(let n=0;n<t;n++)e[n]===10?(i++,a=0):a++;throw SyntaxError(n||(t===e.length?`Unexpected end of input while parsing JSON`:r>=32&&r<=126?`Unexpected character ${g(r)} in JSON at position ${t} (line ${i}, column ${a})`:`Unexpected byte 0x${r.toString(16)} in JSON at position ${t} (line ${i}, column ${a})`))}function v(e){if(!(e instanceof Uint8Array))throw Error(`JSON input must be a Uint8Array`);let t=[],n=[],r=[],i=e.length,a=null,o=0,s,c=0;for(;c<i;){let l=e[c++],u;if(!(l<=32)){switch(o===2&&a===null&&l!==34&&l!==125&&_(e,--c),l){case 116:(e[c++]!==114||e[c++]!==117||e[c++]!==101)&&_(e,--c),u=!0;break;case 102:(e[c++]!==97||e[c++]!==108||e[c++]!==115||e[c++]!==101)&&_(e,--c),u=!1;break;case 110:(e[c++]!==117||e[c++]!==108||e[c++]!==108)&&_(e,--c),u=null;break;case 45:case 46:case 48:case 49:case 50:case 51:case 52:case 53:case 54:case 55:case 56:case 57:{let t=c;for(u=g(l),l=e[c];;){switch(l){case 43:case 45:case 46:case 48:case 49:case 50:case 51:case 52:case 53:case 54:case 55:case 56:case 57:case 101:case 69:u+=g(l),l=e[++c];continue}break}u=+u,isNaN(u)&&_(e,--t,`Invalid number`);break}case 34:for(u=``;c>=i&&_(e,i),(l=e[c++])!==34;)if(l===92)switch(e[c++]){case 34:u+=`"`;break;case 47:u+=`/`;break;case 92:u+=`\\`;break;case 98:u+=`\b`;break;case 102:u+=`\f`;break;case 110:u+=`
`;break;case 114:u+=`\r`;break;case 116:u+=`	`;break;case 117:{let t=0;for(let n=0;n<4;n++)l=e[c++],t<<=4,l>=48&&l<=57?t|=l-48:l>=97&&l<=102?t|=l+-87:l>=65&&l<=70?t|=l+-55:_(e,--c);u+=g(t);break}default:_(e,--c)}else if(l<=127)u+=g(l);else if((l&224)==192)u+=g((l&31)<<6|e[c++]&63);else if((l&240)==224)u+=g((l&15)<<12|(e[c++]&63)<<6|e[c++]&63);else if((l&248)==240){let t=(l&7)<<18|(e[c++]&63)<<12|(e[c++]&63)<<6|e[c++]&63;t>65535&&(t-=65536,u+=g(t>>10&1023|55296),t=56320|t&1023),u+=g(t)}u[0];break;case 91:u=[],t.push(a),n.push(s),r.push(o),a=null,s=u,o=1;continue;case 123:u={},t.push(a),n.push(s),r.push(o),a=null,s=u,o=2;continue;case 93:o!==1&&_(e,--c),u=s,a=t.pop(),s=n.pop(),o=r.pop();break;case 125:o!==2&&_(e,--c),u=s,a=t.pop(),s=n.pop(),o=r.pop();break;default:_(e,--c)}for(l=e[c];l<=32;)l=e[++c];switch(o){case 0:if(c===i)return u;break;case 1:if(s.push(u),l===44){c++;continue}if(l===93)continue;break;case 2:if(a===null){if(a=u,l===58){c++;continue}}else{if(s[a]=u,a=null,l===44){c++;continue}if(l===125)continue}}break}}_(e,c)}var y=JSON.stringify,b=`warning`,x=`silent`;function S(e,t){let n=[];for(let r of e){if(V(r,t),r.indexOf(`,`)>=0)throw Error(`Invalid ${t}: ${r}`);n.push(r)}return n.join(`,`)}var C=()=>null,w=e=>typeof e==`boolean`?null:`a boolean`,T=e=>typeof e==`string`?null:`a string`,E=e=>e instanceof RegExp?null:`a RegExp object`,D=e=>typeof e==`number`&&e===(e|0)?null:`an integer`,ee=e=>typeof e==`number`&&e===(e|0)&&e>=0&&e<=65535?null:`a valid port number`,O=e=>typeof e==`function`?null:`a function`,k=e=>Array.isArray(e)?null:`an array`,A=e=>Array.isArray(e)&&e.every(e=>typeof e==`string`)?null:`an array of strings`,j=e=>typeof e==`object`&&e&&!Array.isArray(e)?null:`an object`,M=e=>typeof e==`object`&&e?null:`an array or an object`,N=e=>e instanceof WebAssembly.Module?null:`a WebAssembly.Module`,P=e=>typeof e==`object`&&!Array.isArray(e)?null:`an object or null`,te=e=>typeof e==`string`||typeof e==`boolean`?null:`a string or a boolean`,F=e=>typeof e==`string`||typeof e==`object`&&e&&!Array.isArray(e)?null:`a string or an object`,ne=e=>typeof e==`string`||Array.isArray(e)&&e.every(e=>typeof e==`string`)?null:`a string or an array of strings`,I=e=>typeof e==`string`||e instanceof Uint8Array?null:`a string or a Uint8Array`,L=e=>typeof e==`string`||e instanceof URL?null:`a string or a URL`;function R(e,t,n,r){let i=e[n];if(t[n+``]=!0,i===void 0)return;let a=r(i);if(a!==null)throw Error(`${y(n)} must be ${a}`);return i}function z(e,t,n){for(let r in e)if(!(r in t))throw Error(`Invalid option ${n}: ${y(r)}`)}function re(e){let t;if(e!==void 0){t=/* @__PURE__ */ Object.create(null);for(let n in e){let r=e[n];if(typeof r==`string`||r===!1)t[n]=r;else throw Error(`Expected ${y(n)} in mangle cache to map to either a string or false`)}}return t}function B(e,t,n,r,i){let a=R(t,n,`color`,w),o=R(t,n,`logLevel`,T),s=R(t,n,`logLimit`,D),c=R(t,n,`logStyle`,T);a===void 0?r&&e.push(`--color=true`):e.push(`--color=${a}`),e.push(`--log-level=${o||i}`),e.push(`--log-limit=${s||0}`),c&&e.push(`--log-style=${c}`)}function V(e,t,n){if(typeof e!=`string`)throw Error(`Expected value for ${t}${n===void 0?``:` `+y(n)} to be a string, got ${typeof e} instead`);return e}function H(e,t,n){let r=R(t,n,`legalComments`,T),i=R(t,n,`sourceRoot`,T),a=R(t,n,`sourcesContent`,w),o=R(t,n,`target`,ne),s=R(t,n,`format`,T),c=R(t,n,`globalName`,T),l=R(t,n,`mangleProps`,E),u=R(t,n,`reserveProps`,E),d=R(t,n,`mangleQuoted`,w),f=R(t,n,`minify`,w),p=R(t,n,`minifySyntax`,w),m=R(t,n,`minifyWhitespace`,w),h=R(t,n,`minifyIdentifiers`,w),g=R(t,n,`lineLimit`,D),_=R(t,n,`drop`,A),v=R(t,n,`dropLabels`,A),b=R(t,n,`charset`,T),x=R(t,n,`treeShaking`,w),C=R(t,n,`ignoreAnnotations`,w),ee=R(t,n,`jsx`,T),O=R(t,n,`jsxFactory`,T),k=R(t,n,`jsxFragment`,T),M=R(t,n,`jsxImportSource`,T),N=R(t,n,`jsxDev`,w),P=R(t,n,`jsxSideEffects`,w),te=R(t,n,`define`,j),I=R(t,n,`logOverride`,j),L=R(t,n,`supported`,j),z=R(t,n,`pure`,A),re=R(t,n,`keepNames`,w),B=R(t,n,`platform`,T),H=R(t,n,`tsconfigRaw`,F),U=R(t,n,`absPaths`,A);if(r&&e.push(`--legal-comments=${r}`),i!==void 0&&e.push(`--source-root=${i}`),a!==void 0&&e.push(`--sources-content=${a}`),o&&e.push(`--target=${S(Array.isArray(o)?o:[o],`target`)}`),s&&e.push(`--format=${s}`),c&&e.push(`--global-name=${c}`),B&&e.push(`--platform=${B}`),H&&e.push(`--tsconfig-raw=${typeof H==`string`?H:JSON.stringify(H)}`),f&&e.push(`--minify`),p&&e.push(`--minify-syntax`),m&&e.push(`--minify-whitespace`),h&&e.push(`--minify-identifiers`),g&&e.push(`--line-limit=${g}`),b&&e.push(`--charset=${b}`),x!==void 0&&e.push(`--tree-shaking=${x}`),C&&e.push(`--ignore-annotations`),_)for(let t of _)e.push(`--drop:${V(t,`drop`)}`);if(v&&e.push(`--drop-labels=${S(v,`drop label`)}`),U&&e.push(`--abs-paths=${S(U,`abs paths`)}`),l&&e.push(`--mangle-props=${Q(l)}`),u&&e.push(`--reserve-props=${Q(u)}`),d!==void 0&&e.push(`--mangle-quoted=${d}`),ee&&e.push(`--jsx=${ee}`),O&&e.push(`--jsx-factory=${O}`),k&&e.push(`--jsx-fragment=${k}`),M&&e.push(`--jsx-import-source=${M}`),N&&e.push(`--jsx-dev`),P&&e.push(`--jsx-side-effects`),te)for(let t in te){if(t.indexOf(`=`)>=0)throw Error(`Invalid define: ${t}`);e.push(`--define:${t}=${V(te[t],`define`,t)}`)}if(I)for(let t in I){if(t.indexOf(`=`)>=0)throw Error(`Invalid log override: ${t}`);e.push(`--log-override:${t}=${V(I[t],`log override`,t)}`)}if(L)for(let t in L){if(t.indexOf(`=`)>=0)throw Error(`Invalid supported: ${t}`);let n=L[t];if(typeof n!=`boolean`)throw Error(`Expected value for supported ${y(t)} to be a boolean, got ${typeof n} instead`);e.push(`--supported:${t}=${n}`)}if(z)for(let t of z)e.push(`--pure:${V(t,`pure`)}`);re&&e.push(`--keep-names`)}function U(e,t,n,r){let i=[],a=/* @__PURE__ */ Object.create(null);B(i,t,a,n,r),H(i,t,a);let o=R(t,a,`sourcemap`,te),s=R(t,a,`sourcefile`,T),c=R(t,a,`loader`,T),l=R(t,a,`banner`,T),u=R(t,a,`footer`,T),d=R(t,a,`mangleCache`,j);return z(t,a,`in ${e}() call`),o&&i.push(`--sourcemap=${o===!0?`external`:o}`),s&&i.push(`--sourcefile=${s}`),c&&i.push(`--loader=${c}`),l&&i.push(`--banner=${l}`),u&&i.push(`--footer=${u}`),{flags:i,mangleCache:re(d)}}var W=(e,t,n,r,i,a,o,c,l)=>s(null,null,function*(){let u=[],f=[],p={},m={},h=[],g=0,_=0,v=[],b=!1;c=[...c];for(let n of c){let a={};if(typeof n!=`object`)throw Error(`Plugin at index ${_} must be an object`);let s=R(n,a,`name`,T);if(typeof s!=`string`||s===``)throw Error(`Plugin at index ${_} is missing a name`);try{let c=R(n,a,`setup`,O);if(typeof c!=`function`)throw Error(`Plugin is missing a setup function`);z(n,a,`on plugin ${y(s)}`);let d={name:s,onStart:!1,onEnd:!1,onResolve:[],onLoad:[]};_++;let x=c({initialOptions:o,resolve:(n,i={})=>{if(!b)throw Error(`Cannot call "resolve" before plugin setup has completed`);if(typeof n!=`string`)throw Error(`The path to resolve must be a string`);let a=/* @__PURE__ */ Object.create(null),o=R(i,a,`pluginName`,T),c=R(i,a,`importer`,T),u=R(i,a,`namespace`,T),d=R(i,a,`resolveDir`,T),f=R(i,a,`kind`,T),p=R(i,a,`pluginData`,C),m=R(i,a,`with`,j);return z(i,a,`in resolve() call`),new Promise((i,a)=>{let h={command:`resolve`,path:n,key:e,pluginName:s};if(o!=null&&(h.pluginName=o),c!=null&&(h.importer=c),u!=null&&(h.namespace=u),d!=null&&(h.resolveDir=d),f!=null)h.kind=f;else throw Error(`Must specify "kind" when calling "resolve"`);p!=null&&(h.pluginData=l.store(p)),m!=null&&(h.with=oe(m,`with`)),t(r,h,(e,t)=>{e===null?i({errors:Y(t.errors,l),warnings:Y(t.warnings,l),path:t.path,external:t.external,sideEffects:t.sideEffects,namespace:t.namespace,suffix:t.suffix,pluginData:l.load(t.pluginData)}):a(Error(e))})})},onStart(e){let t=G(/* @__PURE__ */ Error(`This error came from the "onStart" callback registered here:`),i,`onStart`);u.push({name:s,callback:e,note:t}),d.onStart=!0},onEnd(e){let t=G(/* @__PURE__ */ Error(`This error came from the "onEnd" callback registered here:`),i,`onEnd`);f.push({name:s,callback:e,note:t}),d.onEnd=!0},onResolve(e,t){let n=G(/* @__PURE__ */ Error(`This error came from the "onResolve" callback registered here:`),i,`onResolve`),r={},a=R(e,r,`filter`,E),o=R(e,r,`namespace`,T);if(z(e,r,`in onResolve() call for plugin ${y(s)}`),a==null)throw Error(`onResolve() call is missing a filter`);let c=g++;p[c]={name:s,callback:t,note:n},d.onResolve.push({id:c,filter:Q(a),namespace:o||``})},onLoad(e,t){let n=G(/* @__PURE__ */ Error(`This error came from the "onLoad" callback registered here:`),i,`onLoad`),r={},a=R(e,r,`filter`,E),o=R(e,r,`namespace`,T);if(z(e,r,`in onLoad() call for plugin ${y(s)}`),a==null)throw Error(`onLoad() call is missing a filter`);let c=g++;m[c]={name:s,callback:t,note:n},d.onLoad.push({id:c,filter:Q(a),namespace:o||``})},onDispose(e){h.push(e)},esbuild:i.esbuild});x&&(yield x),v.push(d)}catch(e){return{ok:!1,error:e,pluginName:s}}}a[`on-start`]=(e,t)=>s(null,null,function*(){l.clear();let t={errors:[],warnings:[]};yield Promise.all(u.map(e=>s(null,[e],function*({name:e,callback:n,note:r}){try{let r=yield n();if(r!=null){if(typeof r!=`object`)throw Error(`Expected onStart() callback in plugin ${y(e)} to return an object`);let n={},i=R(r,n,`errors`,k),a=R(r,n,`warnings`,k);z(r,n,`from onStart() callback in plugin ${y(e)}`),i!=null&&t.errors.push(...X(i,`errors`,l,e,void 0)),a!=null&&t.warnings.push(...X(a,`warnings`,l,e,void 0))}}catch(n){t.errors.push(K(n,i,l,r&&r(),e))}}))),n(e,t)}),a[`on-resolve`]=(e,t)=>s(null,null,function*(){let r={},a=``,o,s;for(let e of t.ids)try{({name:a,callback:o,note:s}=p[e]);let n=yield o({path:t.path,importer:t.importer,namespace:t.namespace,resolveDir:t.resolveDir,kind:t.kind,pluginData:l.load(t.pluginData),with:t.with});if(n!=null){if(typeof n!=`object`)throw Error(`Expected onResolve() callback in plugin ${y(a)} to return an object`);let t={},i=R(n,t,`pluginName`,T),o=R(n,t,`path`,T),s=R(n,t,`namespace`,T),c=R(n,t,`suffix`,T),u=R(n,t,`external`,w),d=R(n,t,`sideEffects`,w),f=R(n,t,`pluginData`,C),p=R(n,t,`errors`,k),m=R(n,t,`warnings`,k),h=R(n,t,`watchFiles`,A),g=R(n,t,`watchDirs`,A);z(n,t,`from onResolve() callback in plugin ${y(a)}`),r.id=e,i!=null&&(r.pluginName=i),o!=null&&(r.path=o),s!=null&&(r.namespace=s),c!=null&&(r.suffix=c),u!=null&&(r.external=u),d!=null&&(r.sideEffects=d),f!=null&&(r.pluginData=l.store(f)),p!=null&&(r.errors=X(p,`errors`,l,a,void 0)),m!=null&&(r.warnings=X(m,`warnings`,l,a,void 0)),h!=null&&(r.watchFiles=Z(h,`watchFiles`)),g!=null&&(r.watchDirs=Z(g,`watchDirs`));break}}catch(t){r={id:e,errors:[K(t,i,l,s&&s(),a)]};break}n(e,r)}),a[`on-load`]=(e,t)=>s(null,null,function*(){let r={},a=``,o,s;for(let e of t.ids)try{({name:a,callback:o,note:s}=m[e]);let n=yield o({path:t.path,namespace:t.namespace,suffix:t.suffix,pluginData:l.load(t.pluginData),with:t.with});if(n!=null){if(typeof n!=`object`)throw Error(`Expected onLoad() callback in plugin ${y(a)} to return an object`);let t={},i=R(n,t,`pluginName`,T),o=R(n,t,`contents`,I),s=R(n,t,`resolveDir`,T),c=R(n,t,`pluginData`,C),u=R(n,t,`loader`,T),f=R(n,t,`errors`,k),p=R(n,t,`warnings`,k),m=R(n,t,`watchFiles`,A),h=R(n,t,`watchDirs`,A);z(n,t,`from onLoad() callback in plugin ${y(a)}`),r.id=e,i!=null&&(r.pluginName=i),o instanceof Uint8Array?r.contents=o:o!=null&&(r.contents=d(o)),s!=null&&(r.resolveDir=s),c!=null&&(r.pluginData=l.store(c)),u!=null&&(r.loader=u),f!=null&&(r.errors=X(f,`errors`,l,a,void 0)),p!=null&&(r.warnings=X(p,`warnings`,l,a,void 0)),m!=null&&(r.watchFiles=Z(m,`watchFiles`)),h!=null&&(r.watchDirs=Z(h,`watchDirs`));break}}catch(t){r={id:e,errors:[K(t,i,l,s&&s(),a)]};break}n(e,r)});let x=(e,t)=>t([],[]);return f.length>0&&(x=(e,t)=>{s(null,null,function*(){let n=[],r=[];for(let{name:t,callback:a,note:o}of f){let s,c;try{let n=yield a(e);if(n!=null){if(typeof n!=`object`)throw Error(`Expected onEnd() callback in plugin ${y(t)} to return an object`);let e={},r=R(n,e,`errors`,k),i=R(n,e,`warnings`,k);z(n,e,`from onEnd() callback in plugin ${y(t)}`),r!=null&&(s=X(r,`errors`,l,t,void 0)),i!=null&&(c=X(i,`warnings`,l,t,void 0))}}catch(e){s=[K(e,i,l,o&&o(),t)]}if(s){n.push(...s);try{e.errors.push(...s)}catch{}}if(c){r.push(...c);try{e.warnings.push(...c)}catch{}}}t(n,r)})}),b=!0,{ok:!0,requestPlugins:v,runOnEndCallbacks:x,scheduleOnDisposeCallbacks:()=>{for(let e of h)setTimeout(()=>e(),0)}}});function ie(){let e=/* @__PURE__ */ new Map,t=0;return{clear(){e.clear()},load(t){return e.get(t)},store(n){if(n===void 0)return-1;let r=t++;return e.set(r,n),r}}}function G(e,t,n){let r,i=!1;return()=>{if(i)return r;i=!0;try{let i=(e.stack+``).split(`
`);i.splice(1,1);let a=q(t,i,n);if(a)return r={text:e.message,location:a}}catch{}}}function K(e,t,n,r,i){let a=`Internal error`,o=null;try{a=(e&&e.message||e)+``}catch{}try{o=q(t,(e.stack+``).split(`
`),``)}catch{}return{id:``,pluginName:i,text:a,location:o,notes:r?[r]:[],detail:n?n.store(e):-1}}function q(e,t,n){let r=`    at `;if(e.readFileSync&&!t[0].startsWith(r)&&t[1].startsWith(r))for(let i=1;i<t.length;i++){let a=t[i];if(a.startsWith(r))for(a=a.slice(7);;){let r=/^(?:new |async )?\S+ \((.*)\)$/.exec(a);if(r)a=r[1];else if(r=/^eval at \S+ \((.*)\)(?:, \S+:\d+:\d+)?$/.exec(a))a=r[1];else{if(r=/^(\S+):(\d+):(\d+)$/.exec(a)){let i;try{i=e.readFileSync(r[1],`utf8`)}catch{break}let a=i.split(/\r\n|\r|\n|\u2028|\u2029/)[r[2]-1]||``,o=r[3]-1,s=a.slice(o,o+n.length)===n?n.length:0;return{file:r[1],namespace:`file`,line:+r[2],column:d(a.slice(0,o)).length,length:d(a.slice(o,o+s)).length,lineText:a+`
`+t.slice(1).join(`
`),suggestion:``}}break}}}return null}function J(e,t,n){e+=t.length<1?``:` with ${t.length} error${t.length<2?``:`s`}:`+t.slice(0,6).map((e,t)=>{if(t===5)return`
...`;if(!e.location)return`
error: ${e.text}`;let{file:n,line:r,column:i}=e.location;return`
${n}:${r}:${i}: ERROR: ${e.pluginName?`[plugin: ${e.pluginName}] `:``}${e.text}`}).join(``);let r=Error(e);for(let[e,i]of[[`errors`,t],[`warnings`,n]])Object.defineProperty(r,e,{configurable:!0,enumerable:!0,get:()=>i,set:t=>Object.defineProperty(r,e,{configurable:!0,enumerable:!0,value:t})});return r}function Y(e,t){for(let n of e)n.detail=t.load(n.detail);return e}function ae(e,t,n){if(e==null)return null;let r={},i=R(e,r,`file`,T),a=R(e,r,`namespace`,T),o=R(e,r,`line`,D),s=R(e,r,`column`,D),c=R(e,r,`length`,D),l=R(e,r,`lineText`,T),u=R(e,r,`suggestion`,T);if(z(e,r,t),l){let e=l.slice(0,(s&&s>0?s:0)+(c&&c>0?c:0)+(n&&n>0?n:80));!/[\x7F-\uFFFF]/.test(e)&&!/\n/.test(l)&&(l=e)}return{file:i||``,namespace:a||``,line:o||0,column:s||0,length:c||0,lineText:l||``,suggestion:u||``}}function X(e,t,n,r,i){let a=[],o=0;for(let s of e){let e={},c=R(s,e,`id`,T),l=R(s,e,`pluginName`,T),u=R(s,e,`text`,T),d=R(s,e,`location`,P),f=R(s,e,`notes`,k),p=R(s,e,`detail`,C),m=`in element ${o} of "${t}"`;z(s,e,m);let h=[];if(f)for(let e of f){let t={},n=R(e,t,`text`,T),r=R(e,t,`location`,P);z(e,t,m),h.push({text:n||``,location:ae(r,m,i)})}a.push({id:c||``,pluginName:l||r,text:u||``,location:ae(d,m,i),notes:h,detail:n?n.store(p):-1}),o++}return a}function Z(e,t){let n=[];for(let r of e){if(typeof r!=`string`)throw Error(`${y(t)} must be an array of strings`);n.push(r)}return n}function oe(e,t){let n=/* @__PURE__ */ Object.create(null);for(let r in e){let i=e[r];if(typeof i!=`string`)throw Error(`key ${y(r)} in object ${y(t)} must be a string`);n[r]=i}return n}function se({path:e,contents:t,hash:n}){let r=null;return{path:e,contents:t,hash:n,get text(){let e=this.contents;return(r===null||e!==t)&&(t=e,r=f(e)),r}}}function Q(e){let t=e.source;return e.flags&&(t=`(?${e.flags})${t}`),t}function ce(e){let t;try{t=f(e)}catch{return v(e)}return JSON.parse(t)}var le=`0.28.2`,ue=e=>ut().build(e),de=e=>ut().context(e),et=(e,t)=>ut().transform(e,t),tt=(e,t)=>ut().formatMessages(e,t),nt=(e,t)=>ut().analyzeMetafile(e,t),rt=()=>{throw Error(`The "buildSync" API only works in node`)},it=()=>{throw Error(`The "transformSync" API only works in node`)},$=()=>{throw Error(`The "formatMessagesSync" API only works in node`)},at=()=>{throw Error(`The "analyzeMetafileSync" API only works in node`)},ot=()=>(ct&&ct(),Promise.resolve()),st,ct,lt,ut=()=>{if(lt)return lt;throw Error(st?`You need to wait for the promise returned from "initialize" to be resolved before calling this`:`You need to call "initialize" before calling this`)},dt=e=>{e=function(e){let t=/* @__PURE__ */ Object.create(null),n=R(e,t,`wasmURL`,L),r=R(e,t,`wasmModule`,N),i=R(e,t,`worker`,w);return z(e,t,`in initialize() call`),{wasmURL:n,wasmModule:r,worker:i}}(e||{});let t=e.wasmURL,n=e.wasmModule,r=e.worker!==!1;if(!t&&!n)throw Error(`Must provide either the "wasmURL" option or the "wasmModule" option`);if(st)throw Error(`Cannot call "initialize" more than once`);return(st=en(t||``,n,r)).catch(()=>{st=void 0}),st},en=(e,t,n)=>s(null,null,function*(){let r,i,a=new Promise(e=>i=e);if(n){let e=new Blob([`onmessage=((postMessage) => {
      // Copyright 2018 The Go Authors. All rights reserved.
      // Use of this source code is governed by a BSD-style
      // license that can be found in the LICENSE file.
      var __async = (__this, __arguments, generator) => {
        return new Promise((resolve, reject) => {
          var fulfilled = (value) => {
            try {
              step(generator.next(value));
            } catch (e) {
              reject(e);
            }
          };
          var rejected = (value) => {
            try {
              step(generator.throw(value));
            } catch (e) {
              reject(e);
            }
          };
          var step = (x) => x.done ? resolve(x.value) : Promise.resolve(x.value).then(fulfilled, rejected);
          step((generator = generator.apply(__this, __arguments)).next());
        });
      };
      let onmessage;
      let globalThis = {};
      for (let o = self; o; o = Object.getPrototypeOf(o))
        for (let k of Object.getOwnPropertyNames(o))
          if (!(k in globalThis))
            Object.defineProperty(globalThis, k, { get: () => self[k] });
      "use strict";
      (() => {
        const enosys = () => {
          const err = new Error("not implemented");
          err.code = "ENOSYS";
          return err;
        };
        if (!globalThis.fs) {
          let outputBuf = "";
          globalThis.fs = {
            constants: { O_WRONLY: -1, O_RDWR: -1, O_CREAT: -1, O_TRUNC: -1, O_APPEND: -1, O_EXCL: -1, O_DIRECTORY: -1 },
            // unused
            writeSync(fd, buf) {
              outputBuf += decoder.decode(buf);
              const nl = outputBuf.lastIndexOf("\\n");
              if (nl != -1) {
                console.log(outputBuf.substring(0, nl));
                outputBuf = outputBuf.substring(nl + 1);
              }
              return buf.length;
            },
            write(fd, buf, offset, length, position, callback) {
              if (offset !== 0 || length !== buf.length || position !== null) {
                callback(enosys());
                return;
              }
              const n = this.writeSync(fd, buf);
              callback(null, n);
            },
            chmod(path, mode, callback) {
              callback(enosys());
            },
            chown(path, uid, gid, callback) {
              callback(enosys());
            },
            close(fd, callback) {
              callback(enosys());
            },
            fchmod(fd, mode, callback) {
              callback(enosys());
            },
            fchown(fd, uid, gid, callback) {
              callback(enosys());
            },
            fstat(fd, callback) {
              callback(enosys());
            },
            fsync(fd, callback) {
              callback(null);
            },
            ftruncate(fd, length, callback) {
              callback(enosys());
            },
            lchown(path, uid, gid, callback) {
              callback(enosys());
            },
            link(path, link, callback) {
              callback(enosys());
            },
            lstat(path, callback) {
              callback(enosys());
            },
            mkdir(path, perm, callback) {
              callback(enosys());
            },
            open(path, flags, mode, callback) {
              callback(enosys());
            },
            read(fd, buffer, offset, length, position, callback) {
              callback(enosys());
            },
            readdir(path, callback) {
              callback(enosys());
            },
            readlink(path, callback) {
              callback(enosys());
            },
            rename(from, to, callback) {
              callback(enosys());
            },
            rmdir(path, callback) {
              callback(enosys());
            },
            stat(path, callback) {
              callback(enosys());
            },
            symlink(path, link, callback) {
              callback(enosys());
            },
            truncate(path, length, callback) {
              callback(enosys());
            },
            unlink(path, callback) {
              callback(enosys());
            },
            utimes(path, atime, mtime, callback) {
              callback(enosys());
            }
          };
        }
        if (!globalThis.process) {
          globalThis.process = {
            getuid() {
              return -1;
            },
            getgid() {
              return -1;
            },
            geteuid() {
              return -1;
            },
            getegid() {
              return -1;
            },
            getgroups() {
              throw enosys();
            },
            pid: -1,
            ppid: -1,
            umask() {
              throw enosys();
            },
            cwd() {
              throw enosys();
            },
            chdir() {
              throw enosys();
            }
          };
        }
        if (!globalThis.path) {
          globalThis.path = {
            resolve(...pathSegments) {
              return pathSegments.join("/");
            }
          };
        }
        if (!globalThis.crypto) {
          throw new Error("globalThis.crypto is not available, polyfill required (crypto.getRandomValues only)");
        }
        if (!globalThis.performance) {
          throw new Error("globalThis.performance is not available, polyfill required (performance.now only)");
        }
        if (!globalThis.TextEncoder) {
          throw new Error("globalThis.TextEncoder is not available, polyfill required");
        }
        if (!globalThis.TextDecoder) {
          throw new Error("globalThis.TextDecoder is not available, polyfill required");
        }
        const encoder = new TextEncoder("utf-8");
        const decoder = new TextDecoder("utf-8");
        globalThis.Go = class {
          constructor() {
            this.argv = ["js"];
            this.env = {};
            this.exit = (code) => {
              if (code !== 0) {
                console.warn("exit code:", code);
              }
            };
            this._exitPromise = new Promise((resolve) => {
              this._resolveExitPromise = resolve;
            });
            this._pendingEvent = null;
            this._scheduledTimeouts = /* @__PURE__ */ new Map();
            this._nextCallbackTimeoutID = 1;
            const setInt64 = (addr, v) => {
              this.mem.setUint32(addr + 0, v, true);
              this.mem.setUint32(addr + 4, Math.floor(v / 4294967296), true);
            };
            const setInt32 = (addr, v) => {
              this.mem.setUint32(addr + 0, v, true);
            };
            const getInt64 = (addr) => {
              const low = this.mem.getUint32(addr + 0, true);
              const high = this.mem.getInt32(addr + 4, true);
              return low + high * 4294967296;
            };
            const loadValue = (addr) => {
              const f = this.mem.getFloat64(addr, true);
              if (f === 0) {
                return void 0;
              }
              if (!isNaN(f)) {
                return f;
              }
              const id = this.mem.getUint32(addr, true);
              return this._values[id];
            };
            const storeValue = (addr, v) => {
              const nanHead = 2146959360;
              if (typeof v === "number" && v !== 0) {
                if (isNaN(v)) {
                  this.mem.setUint32(addr + 4, nanHead, true);
                  this.mem.setUint32(addr, 0, true);
                  return;
                }
                this.mem.setFloat64(addr, v, true);
                return;
              }
              if (v === void 0) {
                this.mem.setFloat64(addr, 0, true);
                return;
              }
              let id = this._ids.get(v);
              if (id === void 0) {
                id = this._idPool.pop();
                if (id === void 0) {
                  id = this._values.length;
                }
                this._values[id] = v;
                this._goRefCounts[id] = 0;
                this._ids.set(v, id);
              }
              this._goRefCounts[id]++;
              let typeFlag = 0;
              switch (typeof v) {
                case "object":
                  if (v !== null) {
                    typeFlag = 1;
                  }
                  break;
                case "string":
                  typeFlag = 2;
                  break;
                case "symbol":
                  typeFlag = 3;
                  break;
                case "function":
                  typeFlag = 4;
                  break;
              }
              this.mem.setUint32(addr + 4, nanHead | typeFlag, true);
              this.mem.setUint32(addr, id, true);
            };
            const loadSlice = (addr) => {
              const array = getInt64(addr + 0);
              const len = getInt64(addr + 8);
              return new Uint8Array(this._inst.exports.mem.buffer, array, len);
            };
            const loadSliceOfValues = (addr) => {
              const array = getInt64(addr + 0);
              const len = getInt64(addr + 8);
              const a = new Array(len);
              for (let i = 0; i < len; i++) {
                a[i] = loadValue(array + i * 8);
              }
              return a;
            };
            const loadString = (addr) => {
              const saddr = getInt64(addr + 0);
              const len = getInt64(addr + 8);
              return decoder.decode(new DataView(this._inst.exports.mem.buffer, saddr, len));
            };
            const testCallExport = (a, b) => {
              this._inst.exports.testExport0();
              return this._inst.exports.testExport(a, b);
            };
            const timeOrigin = Date.now() - performance.now();
            this.importObject = {
              _gotest: {
                add: (a, b) => a + b,
                callExport: testCallExport
              },
              gojs: {
                // Go's SP does not change as long as no Go code is running. Some operations (e.g. calls, getters and setters)
                // may synchronously trigger a Go event handler. This makes Go code get executed in the middle of the imported
                // function. A goroutine can switch to a new stack if the current stack is too small (see morestack function).
                // This changes the SP, thus we have to update the SP used by the imported function.
                // func wasmExit(code int32)
                "runtime.wasmExit": (sp) => {
                  sp >>>= 0;
                  const code = this.mem.getInt32(sp + 8, true);
                  this.exited = true;
                  delete this._inst;
                  delete this._values;
                  delete this._goRefCounts;
                  delete this._ids;
                  delete this._idPool;
                  this.exit(code);
                },
                // func wasmWrite(fd uintptr, p unsafe.Pointer, n int32)
                "runtime.wasmWrite": (sp) => {
                  sp >>>= 0;
                  const fd = getInt64(sp + 8);
                  const p = getInt64(sp + 16);
                  const n = this.mem.getInt32(sp + 24, true);
                  globalThis.fs.writeSync(fd, new Uint8Array(this._inst.exports.mem.buffer, p, n));
                },
                // func resetMemoryDataView()
                "runtime.resetMemoryDataView": (sp) => {
                  sp >>>= 0;
                  this.mem = new DataView(this._inst.exports.mem.buffer);
                },
                // func nanotime1() int64
                "runtime.nanotime1": (sp) => {
                  sp >>>= 0;
                  setInt64(sp + 8, (timeOrigin + performance.now()) * 1e6);
                },
                // func walltime() (sec int64, nsec int32)
                "runtime.walltime": (sp) => {
                  sp >>>= 0;
                  const msec = (/* @__PURE__ */ new Date()).getTime();
                  setInt64(sp + 8, msec / 1e3);
                  this.mem.setInt32(sp + 16, msec % 1e3 * 1e6, true);
                },
                // func scheduleTimeoutEvent(delay int64) int32
                "runtime.scheduleTimeoutEvent": (sp) => {
                  sp >>>= 0;
                  const id = this._nextCallbackTimeoutID;
                  this._nextCallbackTimeoutID++;
                  this._scheduledTimeouts.set(id, setTimeout(
                    () => {
                      this._resume();
                      while (this._scheduledTimeouts.has(id)) {
                        console.warn("scheduleTimeoutEvent: missed timeout event");
                        this._resume();
                      }
                    },
                    getInt64(sp + 8)
                  ));
                  this.mem.setInt32(sp + 16, id, true);
                },
                // func clearTimeoutEvent(id int32)
                "runtime.clearTimeoutEvent": (sp) => {
                  sp >>>= 0;
                  const id = this.mem.getInt32(sp + 8, true);
                  clearTimeout(this._scheduledTimeouts.get(id));
                  this._scheduledTimeouts.delete(id);
                },
                // func getRandomData(r []byte)
                "runtime.getRandomData": (sp) => {
                  sp >>>= 0;
                  crypto.getRandomValues(loadSlice(sp + 8));
                },
                // func finalizeRef(v ref)
                "syscall/js.finalizeRef": (sp) => {
                  sp >>>= 0;
                  const id = this.mem.getUint32(sp + 8, true);
                  this._goRefCounts[id]--;
                  if (this._goRefCounts[id] === 0) {
                    const v = this._values[id];
                    this._values[id] = null;
                    this._ids.delete(v);
                    this._idPool.push(id);
                  }
                },
                // func stringVal(value string) ref
                "syscall/js.stringVal": (sp) => {
                  sp >>>= 0;
                  storeValue(sp + 24, loadString(sp + 8));
                },
                // func valueGet(v ref, p string) ref
                "syscall/js.valueGet": (sp) => {
                  sp >>>= 0;
                  const result = Reflect.get(loadValue(sp + 8), loadString(sp + 16));
                  sp = this._inst.exports.getsp() >>> 0;
                  storeValue(sp + 32, result);
                },
                // func valueSet(v ref, p string, x ref)
                "syscall/js.valueSet": (sp) => {
                  sp >>>= 0;
                  Reflect.set(loadValue(sp + 8), loadString(sp + 16), loadValue(sp + 32));
                },
                // func valueDelete(v ref, p string)
                "syscall/js.valueDelete": (sp) => {
                  sp >>>= 0;
                  Reflect.deleteProperty(loadValue(sp + 8), loadString(sp + 16));
                },
                // func valueIndex(v ref, i int) ref
                "syscall/js.valueIndex": (sp) => {
                  sp >>>= 0;
                  storeValue(sp + 24, Reflect.get(loadValue(sp + 8), getInt64(sp + 16)));
                },
                // valueSetIndex(v ref, i int, x ref)
                "syscall/js.valueSetIndex": (sp) => {
                  sp >>>= 0;
                  Reflect.set(loadValue(sp + 8), getInt64(sp + 16), loadValue(sp + 24));
                },
                // func valueCall(v ref, m string, args []ref) (ref, bool)
                "syscall/js.valueCall": (sp) => {
                  sp >>>= 0;
                  try {
                    const v = loadValue(sp + 8);
                    const m = Reflect.get(v, loadString(sp + 16));
                    const args = loadSliceOfValues(sp + 32);
                    const result = Reflect.apply(m, v, args);
                    sp = this._inst.exports.getsp() >>> 0;
                    storeValue(sp + 56, result);
                    this.mem.setUint8(sp + 64, 1);
                  } catch (err) {
                    sp = this._inst.exports.getsp() >>> 0;
                    storeValue(sp + 56, err);
                    this.mem.setUint8(sp + 64, 0);
                  }
                },
                // func valueInvoke(v ref, args []ref) (ref, bool)
                "syscall/js.valueInvoke": (sp) => {
                  sp >>>= 0;
                  try {
                    const v = loadValue(sp + 8);
                    const args = loadSliceOfValues(sp + 16);
                    const result = Reflect.apply(v, void 0, args);
                    sp = this._inst.exports.getsp() >>> 0;
                    storeValue(sp + 40, result);
                    this.mem.setUint8(sp + 48, 1);
                  } catch (err) {
                    sp = this._inst.exports.getsp() >>> 0;
                    storeValue(sp + 40, err);
                    this.mem.setUint8(sp + 48, 0);
                  }
                },
                // func valueNew(v ref, args []ref) (ref, bool)
                "syscall/js.valueNew": (sp) => {
                  sp >>>= 0;
                  try {
                    const v = loadValue(sp + 8);
                    const args = loadSliceOfValues(sp + 16);
                    const result = Reflect.construct(v, args);
                    sp = this._inst.exports.getsp() >>> 0;
                    storeValue(sp + 40, result);
                    this.mem.setUint8(sp + 48, 1);
                  } catch (err) {
                    sp = this._inst.exports.getsp() >>> 0;
                    storeValue(sp + 40, err);
                    this.mem.setUint8(sp + 48, 0);
                  }
                },
                // func valueLength(v ref) int
                "syscall/js.valueLength": (sp) => {
                  sp >>>= 0;
                  setInt64(sp + 16, parseInt(loadValue(sp + 8).length));
                },
                // valuePrepareString(v ref) (ref, int)
                "syscall/js.valuePrepareString": (sp) => {
                  sp >>>= 0;
                  const str = encoder.encode(String(loadValue(sp + 8)));
                  storeValue(sp + 16, str);
                  setInt64(sp + 24, str.length);
                },
                // valueLoadString(v ref, b []byte)
                "syscall/js.valueLoadString": (sp) => {
                  sp >>>= 0;
                  const str = loadValue(sp + 8);
                  loadSlice(sp + 16).set(str);
                },
                // func valueInstanceOf(v ref, t ref) bool
                "syscall/js.valueInstanceOf": (sp) => {
                  sp >>>= 0;
                  this.mem.setUint8(sp + 24, loadValue(sp + 8) instanceof loadValue(sp + 16) ? 1 : 0);
                },
                // func copyBytesToGo(dst []byte, src ref) (int, bool)
                "syscall/js.copyBytesToGo": (sp) => {
                  sp >>>= 0;
                  const dst = loadSlice(sp + 8);
                  const src = loadValue(sp + 32);
                  if (!(src instanceof Uint8Array || src instanceof Uint8ClampedArray)) {
                    this.mem.setUint8(sp + 48, 0);
                    return;
                  }
                  const toCopy = src.subarray(0, dst.length);
                  dst.set(toCopy);
                  setInt64(sp + 40, toCopy.length);
                  this.mem.setUint8(sp + 48, 1);
                },
                // func copyBytesToJS(dst ref, src []byte) (int, bool)
                "syscall/js.copyBytesToJS": (sp) => {
                  sp >>>= 0;
                  const dst = loadValue(sp + 8);
                  const src = loadSlice(sp + 16);
                  if (!(dst instanceof Uint8Array || dst instanceof Uint8ClampedArray)) {
                    this.mem.setUint8(sp + 48, 0);
                    return;
                  }
                  const toCopy = src.subarray(0, dst.length);
                  dst.set(toCopy);
                  setInt64(sp + 40, toCopy.length);
                  this.mem.setUint8(sp + 48, 1);
                },
                "debug": (value) => {
                  console.log(value);
                }
              }
            };
          }
          run(instance) {
            return __async(this, null, function* () {
              if (!(instance instanceof WebAssembly.Instance)) {
                throw new Error("Go.run: WebAssembly.Instance expected");
              }
              this._inst = instance;
              this.mem = new DataView(this._inst.exports.mem.buffer);
              this._values = [
                // JS values that Go currently has references to, indexed by reference id
                NaN,
                0,
                null,
                true,
                false,
                globalThis,
                this
              ];
              this._goRefCounts = new Array(this._values.length).fill(Infinity);
              this._ids = /* @__PURE__ */ new Map([
                // mapping from JS values to reference ids
                [0, 1],
                [null, 2],
                [true, 3],
                [false, 4],
                [globalThis, 5],
                [this, 6]
              ]);
              this._idPool = [];
              this.exited = false;
              let offset = 4096;
              const strPtr = (str) => {
                const ptr = offset;
                const bytes = encoder.encode(str + "\\0");
                new Uint8Array(this.mem.buffer, offset, bytes.length).set(bytes);
                offset += bytes.length;
                if (offset % 8 !== 0) {
                  offset += 8 - offset % 8;
                }
                return ptr;
              };
              const argc = this.argv.length;
              const argvPtrs = [];
              this.argv.forEach((arg) => {
                argvPtrs.push(strPtr(arg));
              });
              argvPtrs.push(0);
              const keys = Object.keys(this.env).sort();
              keys.forEach((key) => {
                argvPtrs.push(strPtr(\`\${key}=\${this.env[key]}\`));
              });
              argvPtrs.push(0);
              const argv = offset;
              argvPtrs.forEach((ptr) => {
                this.mem.setUint32(offset, ptr, true);
                this.mem.setUint32(offset + 4, 0, true);
                offset += 8;
              });
              const wasmMinDataAddr = 4096 + 8192;
              if (offset >= wasmMinDataAddr) {
                throw new Error("total length of command line and environment variables exceeds limit");
              }
              this._inst.exports.run(argc, argv);
              if (this.exited) {
                this._resolveExitPromise();
              }
              yield this._exitPromise;
            });
          }
          _resume() {
            if (this.exited) {
              throw new Error("Go program has already exited");
            }
            this._inst.exports.resume();
            if (this.exited) {
              this._resolveExitPromise();
            }
          }
          _makeFuncWrapper(id) {
            const go = this;
            return function() {
              const event = { id, this: this, args: arguments };
              go._pendingEvent = event;
              go._resume();
              return event.result;
            };
          }
        };
      })();
      onmessage = ({ data: wasm }) => {
        let decoder = new TextDecoder();
        let fs = globalThis.fs;
        let stderr = "";
        fs.writeSync = (fd, buffer) => {
          if (fd === 1) {
            postMessage(buffer);
          } else if (fd === 2) {
            stderr += decoder.decode(buffer);
            let parts = stderr.split("\\n");
            if (parts.length > 1) console.log(parts.slice(0, -1).join("\\n"));
            stderr = parts[parts.length - 1];
          } else {
            throw new Error("Bad write");
          }
          return buffer.length;
        };
        let stdin = [];
        let resumeStdin;
        let stdinPos = 0;
        onmessage = ({ data }) => {
          if (data.length > 0) {
            stdin.push(data);
            if (resumeStdin) resumeStdin();
          }
          return go;
        };
        fs.read = (fd, buffer, offset, length, position, callback) => {
          if (fd !== 0 || offset !== 0 || length !== buffer.length || position !== null) {
            throw new Error("Bad read");
          }
          if (stdin.length === 0) {
            resumeStdin = () => fs.read(fd, buffer, offset, length, position, callback);
            return;
          }
          let first = stdin[0];
          let count = Math.max(0, Math.min(length, first.length - stdinPos));
          buffer.set(first.subarray(stdinPos, stdinPos + count), offset);
          stdinPos += count;
          if (stdinPos === first.length) {
            stdin.shift();
            stdinPos = 0;
          }
          callback(null, count);
        };
        let go = new globalThis.Go();
        go.argv = ["", \`--service=\${"0.28.2"}\`];
        tryToInstantiateModule(wasm, go).then(
          (instance) => {
            postMessage(null);
            go.run(instance);
          },
          (error) => {
            postMessage(error);
          }
        );
        return go;
      };
      function tryToInstantiateModule(wasm, go) {
        return __async(this, null, function* () {
          if (wasm instanceof WebAssembly.Module) {
            return WebAssembly.instantiate(wasm, go.importObject);
          }
          const res = yield fetch(wasm);
          if (!res.ok) throw new Error(\`Failed to download \${JSON.stringify(wasm)}\`);
          if ("instantiateStreaming" in WebAssembly && /^application\\/wasm($|;)/i.test(res.headers.get("Content-Type") || "")) {
            const result2 = yield WebAssembly.instantiateStreaming(res, go.importObject);
            return result2.instance;
          }
          const bytes = yield res.arrayBuffer();
          const result = yield WebAssembly.instantiate(bytes, go.importObject);
          return result.instance;
        });
      }
      return (m) => onmessage(m);
    })(postMessage)`],{type:`text/javascript`});r=new Worker(URL.createObjectURL(e))}else{let e=(e=>{var t=(e,t,n)=>new Promise((r,i)=>{var a=e=>{try{s(n.next(e))}catch(e){i(e)}},o=e=>{try{s(n.throw(e))}catch(e){i(e)}},s=e=>e.done?r(e.value):Promise.resolve(e.value).then(a,o);s((n=n.apply(e,t)).next())});let n,r={};for(let e=self;e;e=Object.getPrototypeOf(e))for(let t of Object.getOwnPropertyNames(e))t in r||Object.defineProperty(r,t,{get:()=>self[t]});{let e=()=>{let e=/* @__PURE__ */ Error(`not implemented`);return e.code=`ENOSYS`,e};if(!r.fs){let t=``;r.fs={constants:{O_WRONLY:-1,O_RDWR:-1,O_CREAT:-1,O_TRUNC:-1,O_APPEND:-1,O_EXCL:-1,O_DIRECTORY:-1},writeSync(e,n){t+=i.decode(n);let r=t.lastIndexOf(`
`);return r!=-1&&(console.log(t.substring(0,r)),t=t.substring(r+1)),n.length},write(t,n,r,i,a,o){r!==0||i!==n.length||a!==null?o(e()):o(null,this.writeSync(t,n))},chmod(t,n,r){r(e())},chown(t,n,r,i){i(e())},close(t,n){n(e())},fchmod(t,n,r){r(e())},fchown(t,n,r,i){i(e())},fstat(t,n){n(e())},fsync(e,t){t(null)},ftruncate(t,n,r){r(e())},lchown(t,n,r,i){i(e())},link(t,n,r){r(e())},lstat(t,n){n(e())},mkdir(t,n,r){r(e())},open(t,n,r,i){i(e())},read(t,n,r,i,a,o){o(e())},readdir(t,n){n(e())},readlink(t,n){n(e())},rename(t,n,r){r(e())},rmdir(t,n){n(e())},stat(t,n){n(e())},symlink(t,n,r){r(e())},truncate(t,n,r){r(e())},unlink(t,n){n(e())},utimes(t,n,r,i){i(e())}}}if(r.process||={getuid(){return-1},getgid(){return-1},geteuid(){return-1},getegid(){return-1},getgroups(){throw e()},pid:-1,ppid:-1,umask(){throw e()},cwd(){throw e()},chdir(){throw e()}},r.path||={resolve(...e){return e.join(`/`)}},!r.crypto)throw Error(`globalThis.crypto is not available, polyfill required (crypto.getRandomValues only)`);if(!r.performance)throw Error(`globalThis.performance is not available, polyfill required (performance.now only)`);if(!r.TextEncoder)throw Error(`globalThis.TextEncoder is not available, polyfill required`);if(!r.TextDecoder)throw Error(`globalThis.TextDecoder is not available, polyfill required`);let n=new TextEncoder(`utf-8`),i=new TextDecoder(`utf-8`);r.Go=class{constructor(){this.argv=[`js`],this.env={},this.exit=e=>{e!==0&&console.warn(`exit code:`,e)},this._exitPromise=new Promise(e=>{this._resolveExitPromise=e}),this._pendingEvent=null,this._scheduledTimeouts=/* @__PURE__ */ new Map,this._nextCallbackTimeoutID=1;let e=(e,t)=>{this.mem.setUint32(e+0,t,!0),this.mem.setUint32(e+4,Math.floor(t/4294967296),!0)},t=e=>this.mem.getUint32(e+0,!0)+this.mem.getInt32(e+4,!0)*4294967296,a=e=>{let t=this.mem.getFloat64(e,!0);if(t===0)return;if(!isNaN(t))return t;let n=this.mem.getUint32(e,!0);return this._values[n]},o=(e,t)=>{let n=0x7ff80000;if(typeof t==`number`&&t!==0){if(isNaN(t)){this.mem.setUint32(e+4,n,!0),this.mem.setUint32(e,0,!0);return}this.mem.setFloat64(e,t,!0);return}if(t===void 0){this.mem.setFloat64(e,0,!0);return}let r=this._ids.get(t);r===void 0&&((r=this._idPool.pop())===void 0&&(r=this._values.length),this._values[r]=t,this._goRefCounts[r]=0,this._ids.set(t,r)),this._goRefCounts[r]++;let i=0;switch(typeof t){case`object`:t!==null&&(i=1);break;case`string`:i=2;break;case`symbol`:i=3;break;case`function`:i=4}this.mem.setUint32(e+4,n|i,!0),this.mem.setUint32(e,r,!0)},s=e=>{let n=t(e+0),r=t(e+8);return new Uint8Array(this._inst.exports.mem.buffer,n,r)},c=e=>{let n=t(e+0),r=t(e+8),i=Array(r);for(let e=0;e<r;e++)i[e]=a(n+e*8);return i},l=e=>{let n=t(e+0),r=t(e+8);return i.decode(new DataView(this._inst.exports.mem.buffer,n,r))},u=(e,t)=>(this._inst.exports.testExport0(),this._inst.exports.testExport(e,t)),d=Date.now()-performance.now();this.importObject={_gotest:{add:(e,t)=>e+t,callExport:u},gojs:{"runtime.wasmExit":e=>{e>>>=0;let t=this.mem.getInt32(e+8,!0);this.exited=!0,delete this._inst,delete this._values,delete this._goRefCounts,delete this._ids,delete this._idPool,this.exit(t)},"runtime.wasmWrite":e=>{e>>>=0;let n=t(e+8),i=t(e+16),a=this.mem.getInt32(e+24,!0);r.fs.writeSync(n,new Uint8Array(this._inst.exports.mem.buffer,i,a))},"runtime.resetMemoryDataView":e=>{e>>>=0,this.mem=new DataView(this._inst.exports.mem.buffer)},"runtime.nanotime1":t=>{t>>>=0,e(t+8,(d+performance.now())*1e6)},"runtime.walltime":t=>{t>>>=0;let n=(/* @__PURE__ */ new Date()).getTime();e(t+8,n/1e3),this.mem.setInt32(t+16,n%1e3*1e6,!0)},"runtime.scheduleTimeoutEvent":e=>{e>>>=0;let n=this._nextCallbackTimeoutID;this._nextCallbackTimeoutID++,this._scheduledTimeouts.set(n,setTimeout(()=>{for(this._resume();this._scheduledTimeouts.has(n);)console.warn(`scheduleTimeoutEvent: missed timeout event`),this._resume()},t(e+8))),this.mem.setInt32(e+16,n,!0)},"runtime.clearTimeoutEvent":e=>{e>>>=0;let t=this.mem.getInt32(e+8,!0);clearTimeout(this._scheduledTimeouts.get(t)),this._scheduledTimeouts.delete(t)},"runtime.getRandomData":e=>{e>>>=0,crypto.getRandomValues(s(e+8))},"syscall/js.finalizeRef":e=>{e>>>=0;let t=this.mem.getUint32(e+8,!0);if(this._goRefCounts[t]--,this._goRefCounts[t]===0){let e=this._values[t];this._values[t]=null,this._ids.delete(e),this._idPool.push(t)}},"syscall/js.stringVal":e=>{e>>>=0,o(e+24,l(e+8))},"syscall/js.valueGet":e=>{e>>>=0;let t=Reflect.get(a(e+8),l(e+16));e=this._inst.exports.getsp()>>>0,o(e+32,t)},"syscall/js.valueSet":e=>{e>>>=0,Reflect.set(a(e+8),l(e+16),a(e+32))},"syscall/js.valueDelete":e=>{e>>>=0,Reflect.deleteProperty(a(e+8),l(e+16))},"syscall/js.valueIndex":e=>{e>>>=0,o(e+24,Reflect.get(a(e+8),t(e+16)))},"syscall/js.valueSetIndex":e=>{e>>>=0,Reflect.set(a(e+8),t(e+16),a(e+24))},"syscall/js.valueCall":e=>{e>>>=0;try{let t=a(e+8),n=Reflect.get(t,l(e+16)),r=c(e+32),i=Reflect.apply(n,t,r);e=this._inst.exports.getsp()>>>0,o(e+56,i),this.mem.setUint8(e+64,1)}catch(t){e=this._inst.exports.getsp()>>>0,o(e+56,t),this.mem.setUint8(e+64,0)}},"syscall/js.valueInvoke":e=>{e>>>=0;try{let t=a(e+8),n=c(e+16),r=Reflect.apply(t,void 0,n);e=this._inst.exports.getsp()>>>0,o(e+40,r),this.mem.setUint8(e+48,1)}catch(t){e=this._inst.exports.getsp()>>>0,o(e+40,t),this.mem.setUint8(e+48,0)}},"syscall/js.valueNew":e=>{e>>>=0;try{let t=a(e+8),n=c(e+16),r=Reflect.construct(t,n);e=this._inst.exports.getsp()>>>0,o(e+40,r),this.mem.setUint8(e+48,1)}catch(t){e=this._inst.exports.getsp()>>>0,o(e+40,t),this.mem.setUint8(e+48,0)}},"syscall/js.valueLength":t=>{t>>>=0,e(t+16,parseInt(a(t+8).length))},"syscall/js.valuePrepareString":t=>{t>>>=0;let r=n.encode(String(a(t+8)));o(t+16,r),e(t+24,r.length)},"syscall/js.valueLoadString":e=>{e>>>=0;let t=a(e+8);s(e+16).set(t)},"syscall/js.valueInstanceOf":e=>{e>>>=0,this.mem.setUint8(e+24,+(a(e+8)instanceof a(e+16)))},"syscall/js.copyBytesToGo":t=>{t>>>=0;let n=s(t+8),r=a(t+32);if(!(r instanceof Uint8Array||r instanceof Uint8ClampedArray)){this.mem.setUint8(t+48,0);return}let i=r.subarray(0,n.length);n.set(i),e(t+40,i.length),this.mem.setUint8(t+48,1)},"syscall/js.copyBytesToJS":t=>{t>>>=0;let n=a(t+8),r=s(t+16);if(!(n instanceof Uint8Array||n instanceof Uint8ClampedArray)){this.mem.setUint8(t+48,0);return}let i=r.subarray(0,n.length);n.set(i),e(t+40,i.length),this.mem.setUint8(t+48,1)},debug:e=>{console.log(e)}}}}run(e){return t(this,null,function*(){if(!(e instanceof WebAssembly.Instance))throw Error(`Go.run: WebAssembly.Instance expected`);this._inst=e,this.mem=new DataView(this._inst.exports.mem.buffer),this._values=[NaN,0,null,!0,!1,r,this],this._goRefCounts=Array(this._values.length).fill(1/0),this._ids=/* @__PURE__ */ new Map([[0,1],[null,2],[!0,3],[!1,4],[r,5],[this,6]]),this._idPool=[],this.exited=!1;let t=4096,i=e=>{let r=t,i=n.encode(e+`\0`);return new Uint8Array(this.mem.buffer,t,i.length).set(i),(t+=i.length)%8!=0&&(t+=8-t%8),r},a=this.argv.length,o=[];this.argv.forEach(e=>{o.push(i(e))}),o.push(0),Object.keys(this.env).sort().forEach(e=>{o.push(i(`${e}=${this.env[e]}`))}),o.push(0);let s=t;if(o.forEach(e=>{this.mem.setUint32(t,e,!0),this.mem.setUint32(t+4,0,!0),t+=8}),t>=12288)throw Error(`total length of command line and environment variables exceeds limit`);this._inst.exports.run(a,s),this.exited&&this._resolveExitPromise(),yield this._exitPromise})}_resume(){if(this.exited)throw Error(`Go program has already exited`);this._inst.exports.resume(),this.exited&&this._resolveExitPromise()}_makeFuncWrapper(e){let t=this;return function(){let n={id:e,this:this,args:arguments};return t._pendingEvent=n,t._resume(),n.result}}}}return n=({data:i})=>{let a=new TextDecoder,o=r.fs,s=``;o.writeSync=(t,n)=>{if(t===1)e(n);else if(t===2){s+=a.decode(n);let e=s.split(`
`);e.length>1&&console.log(e.slice(0,-1).join(`
`)),s=e[e.length-1]}else throw Error(`Bad write`);return n.length};let c=[],l,u=0;n=({data:e})=>(e.length>0&&(c.push(e),l&&l()),d),o.read=(e,t,n,r,i,a)=>{if(e!==0||n!==0||r!==t.length||i!==null)throw Error(`Bad read`);if(c.length===0){l=()=>o.read(e,t,n,r,i,a);return}let s=c[0],d=Math.max(0,Math.min(r,s.length-u));t.set(s.subarray(u,u+d),n),(u+=d)===s.length&&(c.shift(),u=0),a(null,d)};let d=new r.Go;return d.argv=[``,`--service=0.28.2`],function(e,n){return t(this,null,function*(){if(e instanceof WebAssembly.Module)return WebAssembly.instantiate(e,n.importObject);let t=yield fetch(e);if(!t.ok)throw Error(`Failed to download ${JSON.stringify(e)}`);if(`instantiateStreaming`in WebAssembly&&/^application\/wasm($|;)/i.test(t.headers.get(`Content-Type`)||``))return(yield WebAssembly.instantiateStreaming(t,n.importObject)).instance;let r=yield t.arrayBuffer();return(yield WebAssembly.instantiate(r,n.importObject)).instance})}(i,d).then(t=>{e(null),d.run(t)},t=>{e(t)}),d},e=>n(e)})(e=>r.onmessage({data:e})),t;r={onmessage:null,postMessage:n=>setTimeout(()=>{try{t=e({data:n})}catch(e){i(e)}}),terminate(){if(t)for(let e of t._scheduledTimeouts.values())clearTimeout(e)}}}let o,p,h=new Promise((e,t)=>{o=e,p=t});r.onmessage=({data:e})=>{r.onmessage=({data:e})=>g(e),e?p(e):o()},r.postMessage(t||new URL(e,location.href).toString());let{readFromStdout:g,service:_}=function(e){let t={},n={didClose:!1,reason:``},r={},i=0,a=0,o=/* @__PURE__ */ new Uint8Array(16384),c=0,p=e=>{let t=c+e.length;if(t>o.length){let e=new Uint8Array(t*2);e.set(o),o=e}o.set(e,c),c+=e.length;let n=0;for(;n+4<=c;){let e=m(o,n);if(n+4+e>c)break;n+=4,C(o.subarray(n,n+e)),n+=e}n>0&&(o.copyWithin(0,n,c),c-=n)},h=e=>{n.didClose=!0,e&&(n.reason=`: `+(e.message||e));let t=`The service was stopped`+n.reason;for(let e in r)r[e](t,null);r={}},g=(t,a,o)=>{if(n.didClose)return o(`The service is no longer running`+n.reason,null);let s=i++;r[s]=(e,n)=>{try{o(e,n)}finally{t&&t.unref()}},t&&t.ref(),e.writeToStdin(l({id:s,isRequest:!0,value:a}))},_=(t,r)=>{if(n.didClose)throw Error(`The service is no longer running`+n.reason);e.writeToStdin(l({id:t,isRequest:!1,value:r}))},v=!0,C=n=>{if(v){v=!1;let e=String.fromCharCode(...n);if(e!==`0.28.2`)throw Error(`Cannot start service: Host version "0.28.2" does not match binary version ${y(e)}`);return}let i=function(e){let t=()=>{switch(n.read8()){case 0:return null;case 1:return!!n.read8();case 2:return n.read32();case 3:return f(n.read());case 4:return n.read();case 5:{let e=n.read32(),r=[];for(let n=0;n<e;n++)r.push(t());return r}case 6:{let e=n.read32(),r={};for(let i=0;i<e;i++)r[f(n.read())]=t();return r}default:throw Error(`Invalid packet`)}},n=new u(e),r=n.read32(),i=!(r&1);r>>>=1;let a=t();if(n.ptr!==e.length)throw Error(`Invalid packet`);return{id:r,isRequest:i,value:a}}(n);if(i.isRequest)((n,r)=>s(null,null,function*(){try{if(r.command===`ping`){_(n,{});return}if(typeof r.key==`number`){let e=t[r.key];if(!e)return;let i=e[r.command];if(i){yield i(n,r);return}}throw Error(`Invalid command: `+r.command)}catch(t){let r=[K(t,e,null,void 0,``)];try{_(n,{errors:r})}catch{}}}))(i.id,i.value);else{let e=r[i.id];delete r[i.id],i.value.error?e(i.value.error,{}):e(null,i.value)}};return{readFromStdout:p,afterClose:h,service:{buildOrContext:({callName:n,refs:r,options:i,isTTY:o,defaultWD:s,callback:c})=>{let l=0,u=a++,p={},m={ref(){++l===1&&r&&r.ref()},unref(){--l===0&&(delete t[u],r&&r.unref())}};t[u]=p,m.ref(),function(e,t,n,r,i,a,o,s,c,l,u){let p=ie(),m=e===`context`,h=(e,t)=>{let r=[];try{B(r,s,{},c,b)}catch{}let o=K(e,a,p,void 0,t);n(i,{command:`error`,flags:r,error:o},()=>{o.detail=p.load(o.detail),u(J(m?`Context failed`:`Build failed`,[o],[]),null)})},g;if(typeof s==`object`){let e=s.plugins;if(e!==void 0){if(!Array.isArray(e))return h(/* @__PURE__ */ Error(`"plugins" must be an array`),``);g=e}}if(g&&g.length>0){if(a.isSync)return h(/* @__PURE__ */ Error(`Cannot use plugins in synchronous API calls`),``);W(t,n,r,i,a,o,s,g,p).then(e=>{if(!e.ok)return h(e.error,e.pluginName);try{_(e.requestPlugins,e.runOnEndCallbacks,e.scheduleOnDisposeCallbacks)}catch(e){h(e,``)}},e=>h(e,``));return}try{_(null,(e,t)=>t([],[]),()=>{})}catch(e){h(e,``)}function _(h,g,_){let{entries:v,flags:y,write:x,stdinContents:C,stdinResolveDir:E,absWorkingDir:k,nodePaths:N,mangleCache:P}=function(e,t,n,r,i){let a=[],o=[],s=/* @__PURE__ */ Object.create(null),c=null,l=null;B(a,t,s,n,r),H(a,t,s);let u=R(t,s,`sourcemap`,te),f=R(t,s,`bundle`,w),p=R(t,s,`splitting`,w),m=R(t,s,`preserveSymlinks`,w),h=R(t,s,`metafile`,w),g=R(t,s,`outfile`,T),_=R(t,s,`outdir`,T),v=R(t,s,`outbase`,T),y=R(t,s,`tsconfig`,T),b=R(t,s,`resolveExtensions`,A),x=R(t,s,`nodePaths`,A),C=R(t,s,`mainFields`,A),E=R(t,s,`conditions`,A),D=R(t,s,`external`,A),ee=R(t,s,`packages`,T),O=R(t,s,`alias`,j),k=R(t,s,`loader`,j),N=R(t,s,`outExtension`,j),P=R(t,s,`publicPath`,T),F=R(t,s,`entryNames`,T),ne=R(t,s,`chunkNames`,T),L=R(t,s,`assetNames`,T),U=R(t,s,`inject`,A),W=R(t,s,`banner`,j),ie=R(t,s,`footer`,j),G=R(t,s,`entryPoints`,M),K=R(t,s,`absWorkingDir`,T),q=R(t,s,`stdin`,j),J=R(t,s,`write`,w)??i,Y=R(t,s,`allowOverwrite`,w),ae=R(t,s,`mangleCache`,j);if(s.plugins=!0,z(t,s,`in ${e}() call`),u&&a.push(`--sourcemap${u===!0?``:`=${u}`}`),f&&a.push(`--bundle`),Y&&a.push(`--allow-overwrite`),p&&a.push(`--splitting`),m&&a.push(`--preserve-symlinks`),h&&a.push(`--metafile`),g&&a.push(`--outfile=${g}`),_&&a.push(`--outdir=${_}`),v&&a.push(`--outbase=${v}`),y&&a.push(`--tsconfig=${y}`),ee&&a.push(`--packages=${ee}`),b&&a.push(`--resolve-extensions=${S(b,`resolve extension`)}`),P&&a.push(`--public-path=${P}`),F&&a.push(`--entry-names=${F}`),ne&&a.push(`--chunk-names=${ne}`),L&&a.push(`--asset-names=${L}`),C&&a.push(`--main-fields=${S(C,`main field`)}`),E&&a.push(`--conditions=${S(E,`condition`)}`),D)for(let e of D)a.push(`--external:${V(e,`external`)}`);if(O)for(let e in O){if(e.indexOf(`=`)>=0)throw Error(`Invalid package name in alias: ${e}`);a.push(`--alias:${e}=${V(O[e],`alias`,e)}`)}if(W)for(let e in W){if(e.indexOf(`=`)>=0)throw Error(`Invalid banner file type: ${e}`);a.push(`--banner:${e}=${V(W[e],`banner`,e)}`)}if(ie)for(let e in ie){if(e.indexOf(`=`)>=0)throw Error(`Invalid footer file type: ${e}`);a.push(`--footer:${e}=${V(ie[e],`footer`,e)}`)}if(U)for(let e of U)a.push(`--inject:${V(e,`inject`)}`);if(k)for(let e in k){if(e.indexOf(`=`)>=0)throw Error(`Invalid loader extension: ${e}`);a.push(`--loader:${e}=${V(k[e],`loader`,e)}`)}if(N)for(let e in N){if(e.indexOf(`=`)>=0)throw Error(`Invalid out extension: ${e}`);a.push(`--out-extension:${e}=${V(N[e],`out extension`,e)}`)}if(G){if(Array.isArray(G))for(let e=0,t=G.length;e<t;e++){let t=G[e];if(typeof t==`object`&&t){let n=/* @__PURE__ */ Object.create(null),r=R(t,n,`in`,T),i=R(t,n,`out`,T);if(z(t,n,`in entry point at index `+e),r===void 0)throw Error(`Missing property "in" for entry point at index `+e);if(i===void 0)throw Error(`Missing property "out" for entry point at index `+e);o.push([i,r])}else o.push([``,V(t,`entry point at index `+e)])}else for(let e in G)o.push([e,V(G[e],`entry point`,e)])}if(q){let e=/* @__PURE__ */ Object.create(null),t=R(q,e,`contents`,I),n=R(q,e,`resolveDir`,T),r=R(q,e,`sourcefile`,T),i=R(q,e,`loader`,T);z(q,e,`in "stdin" object`),r&&a.push(`--sourcefile=${r}`),i&&a.push(`--loader=${i}`),n&&(l=n),typeof t==`string`?c=d(t):t instanceof Uint8Array&&(c=t)}let X=[];if(x)for(let e of x)e+=``,X.push(e);return{entries:o,flags:a,write:J,stdinContents:c,stdinResolveDir:l,absWorkingDir:K,nodePaths:X,mangleCache:re(ae)}}(e,s,c,b,a.hasFS);if(x&&!a.hasFS)throw Error(`The "write" option is unavailable in this environment`);let F={command:`build`,key:t,entries:v,flags:y,write:x,stdinContents:C,stdinResolveDir:E,absWorkingDir:k||l,nodePaths:N,context:m};h&&(F.plugins=h),P&&(F.mangleCache=P);let L=(e,t)=>{let n={errors:Y(e.errors,p),warnings:Y(e.warnings,p),outputFiles:void 0,metafile:void 0,mangleCache:void 0},r=n.errors.slice(),i=n.warnings.slice();e.outputFiles&&(n.outputFiles=e.outputFiles.map(se)),e.metafile&&e.metafile.length&&(n.metafile=ce(e.metafile)),e.mangleCache&&(n.mangleCache=e.mangleCache),e.writeToStdout!==void 0&&console.log(f(e.writeToStdout).replace(/\n$/,``)),g(n,(e,a)=>{if(r.length>0||e.length>0)return t(J(`Build failed`,r.concat(e),i.concat(a)),null,e,a);t(null,n,e,a)})},U,W;m&&(o[`on-end`]=(e,t)=>new Promise(n=>{L(t,(t,i,a,o)=>{let s={errors:a,warnings:o};W&&W(t,i),U=void 0,W=void 0,r(e,s),n()})})),n(i,F,(e,s)=>{if(e)return u(Error(e),null);if(!m)return L(s,(e,t)=>(_(),u(e,t)));if(s.errors.length>0)return u(J(`Context failed`,s.errors,s.warnings),null);let c=!1;i.ref(),u(null,{rebuild:()=>U||=new Promise((e,r)=>{let a;W=(t,n)=>{a||=()=>t?r(t):e(n)};let o=()=>{n(i,{command:`rebuild`,key:t},(e,t)=>{e?r(Error(e)):a?a():o()})};o()}),watch:(e={})=>new Promise((r,o)=>{if(!a.hasFS)throw Error(`Cannot use the "watch" API in this environment`);let s={},c=R(e,s,`delay`,D);z(e,s,`in watch() call`);let l={command:`watch`,key:t};c&&(l.delay=c),n(i,l,e=>{e?o(Error(e)):r(void 0)})}),serve:(e={})=>new Promise((s,c)=>{if(!a.hasFS)throw Error(`Cannot use the "serve" API in this environment`);let l={},u=R(e,l,`port`,ee),d=R(e,l,`host`,T),f=R(e,l,`servedir`,T),p=R(e,l,`keyfile`,T),m=R(e,l,`certfile`,T),h=R(e,l,`fallback`,T),g=R(e,l,`cors`,j),_=R(e,l,`onRequest`,O);z(e,l,`in serve() call`);let v={command:`serve`,key:t,onRequest:!!_};if(u!==void 0&&(v.port=u),d!==void 0&&(v.host=d),f!==void 0&&(v.servedir=f),p!==void 0&&(v.keyfile=p),m!==void 0&&(v.certfile=m),h!==void 0&&(v.fallback=h),g){let e={},t=R(g,e,`origin`,ne);z(g,e,`on "cors" object`),Array.isArray(t)?v.corsOrigin=t:t!==void 0&&(v.corsOrigin=[t])}n(i,v,(e,t)=>{if(e)return c(Error(e));_&&(o[`serve-request`]=(e,t)=>{_(t.args),r(e,{})}),s(t)})}),cancel:()=>new Promise(e=>{if(c)return e();n(i,{command:`cancel`,key:t},()=>{e()})}),dispose:()=>new Promise(e=>{if(c)return e();c=!0,n(i,{command:`dispose`,key:t},()=>{e(),_(),i.unref()})})})})}}(n,u,g,_,m,e,p,i,o,s,(e,t)=>{try{c(e,t)}finally{m.unref()}})},transform:({callName:t,refs:n,input:r,options:i,isTTY:a,fs:o,callback:s})=>{let c=ie(),l=l=>{try{if(typeof r!=`string`&&!(r instanceof Uint8Array))throw Error(`The input to "transform" must be a string or a Uint8Array`);let{flags:e,mangleCache:u}=U(t,i,a,x),f={command:`transform`,flags:e,inputFS:l!==null,input:l===null?typeof r==`string`?d(r):r:d(l)};u&&(f.mangleCache=u),g(n,f,(e,t)=>{if(e)return s(Error(e),null);let n=Y(t.errors,c),r=Y(t.warnings,c),i=1,a=()=>{if(--i===0){let e={warnings:r,code:t.code,map:t.map,mangleCache:void 0,legalComments:void 0};`legalComments`in t&&(e.legalComments=t?.legalComments),t.mangleCache&&(e.mangleCache=t?.mangleCache),s(null,e)}};if(n.length>0)return s(J(`Transform failed`,n,r),null);t.codeFS&&(i++,o.readFile(t.code,(e,n)=>{e===null?(t.code=n,a()):s(e,null)})),t.mapFS&&(i++,o.readFile(t.map,(e,n)=>{e===null?(t.map=n,a()):s(e,null)})),a()})}catch(t){let r=[];try{B(r,i,{},a,x)}catch{}let o=K(t,e,c,void 0,``);g(n,{command:`error`,flags:r,error:o},()=>{o.detail=c.load(o.detail),s(J(`Transform failed`,[o],[]),null)})}};if((typeof r==`string`||r instanceof Uint8Array)&&r.length>1048576){let e=l;l=()=>o.writeFile(r,e)}l(null)},formatMessages:({callName:e,refs:t,messages:n,options:r,callback:i})=>{if(!r)throw Error(`Missing second argument in ${e}() call`);let a={},o=R(r,a,`kind`,T),s=R(r,a,`color`,w),c=R(r,a,`terminalWidth`,D),l=R(r,a,`logStyle`,T);if(z(r,a,`in ${e}() call`),o===void 0)throw Error(`Missing "kind" in ${e}() call`);if(o!==`error`&&o!==`warning`)throw Error(`Expected "kind" to be "error" or "warning" in ${e}() call`);let u={command:`format-msgs`,messages:X(n,`messages`,null,``,c),isWarning:o===`warning`};s!==void 0&&(u.color=s),c!==void 0&&(u.terminalWidth=c),l!==void 0&&(u.logStyle=l),g(t,u,(e,t)=>{if(e)return i(Error(e),null);i(null,t.messages)})},analyzeMetafile:({callName:e,refs:t,metafile:n,options:r,callback:i})=>{r===void 0&&(r={});let a={},o=R(r,a,`color`,w),s=R(r,a,`verbose`,w);z(r,a,`in ${e}() call`);let c={command:`analyze-metafile`,metafile:n};o!==void 0&&(c.color=o),s!==void 0&&(c.verbose=s),g(t,c,(e,t)=>{if(e)return i(Error(e),null);i(null,t.result)})}}}}({writeToStdin(e){r.postMessage(e)},isSync:!1,hasFS:!1,esbuild:c});yield h,ct=()=>{r.terminate(),lt=ct=st=void 0},lt={build:e=>new Promise((t,n)=>{a.then(n),_.buildOrContext({callName:`build`,refs:null,options:e,isTTY:!1,defaultWD:`/`,callback:(e,r)=>e?n(e):t(r)})}),context:e=>new Promise((t,n)=>{a.then(n),_.buildOrContext({callName:`context`,refs:null,options:e,isTTY:!1,defaultWD:`/`,callback:(e,r)=>e?n(e):t(r)})}),transform:(e,t)=>new Promise((n,r)=>{a.then(r),_.transform({callName:`transform`,refs:null,input:e,options:t||{},isTTY:!1,fs:{readFile(e,t){t(/* @__PURE__ */ Error(`Internal error`),null)},writeFile(e,t){t(null)}},callback:(e,t)=>e?r(e):n(t)})}),formatMessages:(e,t)=>new Promise((n,r)=>{a.then(r),_.formatMessages({callName:`formatMessages`,refs:null,messages:e,options:t,callback:(e,t)=>e?r(e):n(t)})}),analyzeMetafile:(e,t)=>new Promise((n,r)=>{a.then(r),_.analyzeMetafile({callName:`analyzeMetafile`,refs:null,metafile:typeof e==`string`?e:JSON.stringify(e),options:t,callback:(e,t)=>e?r(e):n(t)})})}}),tn=c})(typeof t==`object`?t:{set exports(e){(typeof self<`u`?self:this).esbuild=e}})})))(),1),ne=new URL(`esbuild-BaXVPFT2.wasm`,self.location.href).href,I=/* @__PURE__ */ e(((e,t)=>{t.exports={MAX_LENGTH:256,MAX_SAFE_COMPONENT_LENGTH:16,MAX_SAFE_BUILD_LENGTH:250,MAX_SAFE_INTEGER:2**53-1||
/* istanbul ignore next */0x1fffffffffffff,RELEASE_TYPES:[`major`,`premajor`,`minor`,`preminor`,`patch`,`prepatch`,`prerelease`],SEMVER_SPEC_VERSION:`2.0.0`,FLAG_INCLUDE_PRERELEASE:1,FLAG_LOOSE:2}})),L=/* @__PURE__ */ e(((e,t)=>{t.exports=typeof process==`object`&&{}.NODE_DEBUG&&/\bsemver\b/i.test({}.NODE_DEBUG)?(...e)=>console.error(`SEMVER`,...e):()=>{}})),R=/* @__PURE__ */ e(((e,t)=>{let{MAX_SAFE_COMPONENT_LENGTH:n,MAX_SAFE_BUILD_LENGTH:r,MAX_LENGTH:i}=I(),a=L();e=t.exports={};let o=e.re=[],s=e.safeRe=[],c=e.src=[],l=e.safeSrc=[],u=e.t={},d=0,f=`[a-zA-Z0-9-]`,p=[[`\\s`,1],[`\\d`,i],[f,r]],m=e=>{for(let[t,n]of p)e=e.split(`${t}*`).join(`${t}{0,${n}}`).split(`${t}+`).join(`${t}{1,${n}}`);return e},h=(e,t,n)=>{let r=m(t),i=d++;a(e,i,t),u[e]=i,c[i]=t,l[i]=r,o[i]=new RegExp(t,n?`g`:void 0),s[i]=new RegExp(r,n?`g`:void 0)};h(`NUMERICIDENTIFIER`,`0|[1-9]\\d*`),h(`NUMERICIDENTIFIERLOOSE`,`\\d+`),h(`NONNUMERICIDENTIFIER`,`\\d*[a-zA-Z-]${f}*`),h(`MAINVERSION`,`(${c[u.NUMERICIDENTIFIER]})\\.(${c[u.NUMERICIDENTIFIER]})\\.(${c[u.NUMERICIDENTIFIER]})`),h(`MAINVERSIONLOOSE`,`(${c[u.NUMERICIDENTIFIERLOOSE]})\\.(${c[u.NUMERICIDENTIFIERLOOSE]})\\.(${c[u.NUMERICIDENTIFIERLOOSE]})`),h(`PRERELEASEIDENTIFIER`,`(?:${c[u.NONNUMERICIDENTIFIER]}|${c[u.NUMERICIDENTIFIER]})`),h(`PRERELEASEIDENTIFIERLOOSE`,`(?:${c[u.NONNUMERICIDENTIFIER]}|${c[u.NUMERICIDENTIFIERLOOSE]})`),h(`PRERELEASE`,`(?:-(${c[u.PRERELEASEIDENTIFIER]}(?:\\.${c[u.PRERELEASEIDENTIFIER]})*))`),h(`PRERELEASELOOSE`,`(?:-?(${c[u.PRERELEASEIDENTIFIERLOOSE]}(?:\\.${c[u.PRERELEASEIDENTIFIERLOOSE]})*))`),h(`BUILDIDENTIFIER`,`${f}+`),h(`BUILD`,`(?:\\+(${c[u.BUILDIDENTIFIER]}(?:\\.${c[u.BUILDIDENTIFIER]})*))`),h(`FULLPLAIN`,`v?${c[u.MAINVERSION]}${c[u.PRERELEASE]}?${c[u.BUILD]}?`),h(`FULL`,`^${c[u.FULLPLAIN]}$`),h(`LOOSEPLAIN`,`[v=\\s]*${c[u.MAINVERSIONLOOSE]}${c[u.PRERELEASELOOSE]}?${c[u.BUILD]}?`),h(`LOOSE`,`^${c[u.LOOSEPLAIN]}$`),h(`GTLT`,`((?:<|>)?=?)`),h(`XRANGEIDENTIFIERLOOSE`,`${c[u.NUMERICIDENTIFIERLOOSE]}|x|X|\\*`),h(`XRANGEIDENTIFIER`,`${c[u.NUMERICIDENTIFIER]}|x|X|\\*`),h(`XRANGEPLAIN`,`[v=\\s]*(${c[u.XRANGEIDENTIFIER]})(?:\\.(${c[u.XRANGEIDENTIFIER]})(?:\\.(${c[u.XRANGEIDENTIFIER]})(?:${c[u.PRERELEASE]})?${c[u.BUILD]}?)?)?`),h(`XRANGEPLAINLOOSE`,`[v=\\s]*(${c[u.XRANGEIDENTIFIERLOOSE]})(?:\\.(${c[u.XRANGEIDENTIFIERLOOSE]})(?:\\.(${c[u.XRANGEIDENTIFIERLOOSE]})(?:${c[u.PRERELEASELOOSE]})?${c[u.BUILD]}?)?)?`),h(`XRANGE`,`^${c[u.GTLT]}\\s*${c[u.XRANGEPLAIN]}$`),h(`XRANGELOOSE`,`^${c[u.GTLT]}\\s*${c[u.XRANGEPLAINLOOSE]}$`),h(`COERCEPLAIN`,`(^|[^\\d])(\\d{1,${n}})(?:\\.(\\d{1,${n}}))?(?:\\.(\\d{1,${n}}))?`),h(`COERCE`,`${c[u.COERCEPLAIN]}(?:$|[^\\d])`),h(`COERCEFULL`,c[u.COERCEPLAIN]+`(?:${c[u.PRERELEASE]})?(?:${c[u.BUILD]})?(?:$|[^\\d])`),h(`COERCERTL`,c[u.COERCE],!0),h(`COERCERTLFULL`,c[u.COERCEFULL],!0),h(`LONETILDE`,`(?:~>?)`),h(`TILDETRIM`,`(\\s*)${c[u.LONETILDE]}\\s+`,!0),e.tildeTrimReplace=`$1~`,h(`TILDE`,`^${c[u.LONETILDE]}${c[u.XRANGEPLAIN]}$`),h(`TILDELOOSE`,`^${c[u.LONETILDE]}${c[u.XRANGEPLAINLOOSE]}$`),h(`LONECARET`,`(?:\\^)`),h(`CARETTRIM`,`(\\s*)${c[u.LONECARET]}\\s+`,!0),e.caretTrimReplace=`$1^`,h(`CARET`,`^${c[u.LONECARET]}${c[u.XRANGEPLAIN]}$`),h(`CARETLOOSE`,`^${c[u.LONECARET]}${c[u.XRANGEPLAINLOOSE]}$`),h(`COMPARATORLOOSE`,`^${c[u.GTLT]}\\s*(${c[u.LOOSEPLAIN]})$|^$`),h(`COMPARATOR`,`^${c[u.GTLT]}\\s*(${c[u.FULLPLAIN]})$|^$`),h(`COMPARATORTRIM`,`(\\s*)${c[u.GTLT]}\\s*(${c[u.LOOSEPLAIN]}|${c[u.XRANGEPLAIN]})`,!0),e.comparatorTrimReplace=`$1$2$3`,h(`HYPHENRANGE`,`^\\s*(${c[u.XRANGEPLAIN]})\\s+-\\s+(${c[u.XRANGEPLAIN]})\\s*$`),h(`HYPHENRANGELOOSE`,`^\\s*(${c[u.XRANGEPLAINLOOSE]})\\s+-\\s+(${c[u.XRANGEPLAINLOOSE]})\\s*$`),h(`STAR`,`(<|>)?=?\\s*\\*`),h(`GTE0`,`^\\s*>=\\s*0\\.0\\.0\\s*$`),h(`GTE0PRE`,`^\\s*>=\\s*0\\.0\\.0-0\\s*$`)})),z=/* @__PURE__ */ e(((e,t)=>{let n=Object.freeze({loose:!0}),r=Object.freeze({});t.exports=e=>e?typeof e==`object`?e:n:r})),re=/* @__PURE__ */ e(((e,t)=>{let n=/^[0-9]+$/,r=(e,t)=>{if(typeof e==`number`&&typeof t==`number`)return e===t?0:e<t?-1:1;let r=n.test(e),i=n.test(t);return r&&i&&(e=+e,t=+t),e===t?0:r&&!i?-1:i&&!r?1:e<t?-1:1};t.exports={compareIdentifiers:r,rcompareIdentifiers:(e,t)=>r(t,e)}})),B=/* @__PURE__ */ e(((e,t)=>{let n=L(),{MAX_LENGTH:r,MAX_SAFE_INTEGER:i}=I(),{safeRe:a,t:o}=R(),s=z(),{compareIdentifiers:c}=re(),l=(e,t)=>{let n=t.split(`.`);if(n.length>e.length)return!1;for(let t=0;t<n.length;t++)if(c(e[t],n[t])!==0)return!1;return!0};t.exports=class e{constructor(t,c){if(c=s(c),t instanceof e){if(t.loose===!!c.loose&&t.includePrerelease===!!c.includePrerelease)return t;t=t.version}else if(typeof t!=`string`)throw TypeError(`Invalid version. Must be a string. Got type "${typeof t}".`);if(t.length>r)throw TypeError(`version is longer than ${r} characters`);n(`SemVer`,t,c),this.options=c,this.loose=!!c.loose,this.includePrerelease=!!c.includePrerelease;let l=t.trim().match(c.loose?a[o.LOOSE]:a[o.FULL]);if(!l)throw TypeError(`Invalid Version: ${t}`);if(this.raw=t,this.major=+l[1],this.minor=+l[2],this.patch=+l[3],this.major>i||this.major<0)throw TypeError(`Invalid major version`);if(this.minor>i||this.minor<0)throw TypeError(`Invalid minor version`);if(this.patch>i||this.patch<0)throw TypeError(`Invalid patch version`);this.prerelease=l[4]?l[4].split(`.`).map(e=>{if(/^[0-9]+$/.test(e)){let t=+e;if(t>=0&&t<i)return t}return e}):[],this.build=l[5]?l[5].split(`.`):[],this.format()}format(){return this.version=`${this.major}.${this.minor}.${this.patch}`,this.prerelease.length&&(this.version+=`-${this.prerelease.join(`.`)}`),this.version}toString(){return this.version}compare(t){if(n(`SemVer.compare`,this.version,this.options,t),!(t instanceof e)){if(typeof t==`string`&&t===this.version)return 0;t=new e(t,this.options)}return t.version===this.version?0:this.compareMain(t)||this.comparePre(t)}compareMain(t){return t instanceof e||(t=new e(t,this.options)),this.major<t.major?-1:this.major>t.major?1:this.minor<t.minor?-1:this.minor>t.minor?1:this.patch<t.patch?-1:+(this.patch>t.patch)}comparePre(t){if(t instanceof e||(t=new e(t,this.options)),this.prerelease.length&&!t.prerelease.length)return-1;if(!this.prerelease.length&&t.prerelease.length)return 1;if(!this.prerelease.length&&!t.prerelease.length)return 0;let r=0;do{let e=this.prerelease[r],i=t.prerelease[r];if(n(`prerelease compare`,r,e,i),e===void 0&&i===void 0)return 0;if(i===void 0)return 1;if(e===void 0)return-1;if(e!==i)return c(e,i)}while(++r)}compareBuild(t){t instanceof e||(t=new e(t,this.options));let r=0;do{let e=this.build[r],i=t.build[r];if(n(`build compare`,r,e,i),e===void 0&&i===void 0)return 0;if(i===void 0)return 1;if(e===void 0)return-1;if(e!==i)return c(e,i)}while(++r)}inc(e,t,n){if(e.startsWith(`pre`)){if(!t&&n===!1)throw Error(`invalid increment argument: identifier is empty`);if(t){let e=`-${t}`.match(this.options.loose?a[o.PRERELEASELOOSE]:a[o.PRERELEASE]);if(!e||e[1]!==t)throw Error(`invalid identifier: ${t}`)}}switch(e){case`premajor`:this.prerelease.length=0,this.patch=0,this.minor=0,this.major++,this.inc(`pre`,t,n);break;case`preminor`:this.prerelease.length=0,this.patch=0,this.minor++,this.inc(`pre`,t,n);break;case`prepatch`:this.prerelease.length=0,this.inc(`patch`,t,n),this.inc(`pre`,t,n);break;case`prerelease`:this.prerelease.length===0&&this.inc(`patch`,t,n),this.inc(`pre`,t,n);break;case`release`:if(this.prerelease.length===0)throw Error(`version ${this.raw} is not a prerelease`);this.prerelease.length=0;break;case`major`:(this.minor!==0||this.patch!==0||this.prerelease.length===0)&&this.major++,this.minor=0,this.patch=0,this.prerelease=[];break;case`minor`:(this.patch!==0||this.prerelease.length===0)&&this.minor++,this.patch=0,this.prerelease=[];break;case`patch`:this.prerelease.length===0&&this.patch++,this.prerelease=[];break;case`pre`:{let e=+!!Number(n);if(this.prerelease.length===0)this.prerelease=[e];else{let r=this.prerelease.length;for(;--r>=0;)typeof this.prerelease[r]==`number`&&(this.prerelease[r]++,r=-2);if(r===-1){if(t===this.prerelease.join(`.`)&&n===!1)throw Error(`invalid increment argument: identifier already exists`);this.prerelease.push(e)}}if(t){let r=[t,e];if(n===!1&&(r=[t]),l(this.prerelease,t)){let e=this.prerelease[t.split(`.`).length];isNaN(e)&&(this.prerelease=r)}else this.prerelease=r}break}default:throw Error(`invalid increment argument: ${e}`)}return this.raw=this.format(),this.build.length&&(this.raw+=`+${this.build.join(`.`)}`),this}}})),V=/* @__PURE__ */ e(((e,t)=>{let n=B();t.exports=(e,t,r=!1)=>{if(e instanceof n)return e;try{return new n(e,t)}catch(e){if(!r)return null;throw e}}})),H=/* @__PURE__ */ e(((e,t)=>{let n=V();t.exports=(e,t)=>{let r=n(e,t);return r?r.version:null}})),U=/* @__PURE__ */ e(((e,t)=>{let n=V();t.exports=(e,t)=>{let r=n(e.trim().replace(/^[=v]+/,``),t);return r?r.version:null}})),W=/* @__PURE__ */ e(((e,t)=>{let n=B();t.exports=(e,t,r,i,a)=>{typeof r==`string`&&(a=i,i=r,r=void 0);try{return new n(e instanceof n?e.version:e,r).inc(t,i,a).version}catch{return null}}})),ie=/* @__PURE__ */ e(((e,t)=>{let n=V();t.exports=(e,t)=>{let r=n(e,null,!0),i=n(t,null,!0),a=r.compare(i);if(a===0)return null;let o=a>0,s=o?r:i,c=o?i:r,l=!!s.prerelease.length;if(c.prerelease.length&&!l){if(!c.patch&&!c.minor)return`major`;if(c.compareMain(s)===0)return c.minor&&!c.patch?`minor`:`patch`}let u=l?`pre`:``;return r.major===i.major?r.minor===i.minor?r.patch===i.patch?`prerelease`:u+`patch`:u+`minor`:u+`major`}})),G=/* @__PURE__ */ e(((e,t)=>{let n=B();t.exports=(e,t)=>new n(e,t).major})),K=/* @__PURE__ */ e(((e,t)=>{let n=B();t.exports=(e,t)=>new n(e,t).minor})),q=/* @__PURE__ */ e(((e,t)=>{let n=B();t.exports=(e,t)=>new n(e,t).patch})),J=/* @__PURE__ */ e(((e,t)=>{let n=V();t.exports=(e,t)=>{let r=n(e,t);return r&&r.prerelease.length?r.prerelease:null}})),Y=/* @__PURE__ */ e(((e,t)=>{let n=B();t.exports=(e,t,r)=>new n(e,r).compare(new n(t,r))})),ae=/* @__PURE__ */ e(((e,t)=>{let n=Y();t.exports=(e,t,r)=>n(t,e,r)})),X=/* @__PURE__ */ e(((e,t)=>{let n=Y();t.exports=(e,t)=>n(e,t,!0)})),Z=/* @__PURE__ */ e(((e,t)=>{let n=B();t.exports=(e,t,r)=>{let i=new n(e,r),a=new n(t,r);return i.compare(a)||i.compareBuild(a)}})),oe=/* @__PURE__ */ e(((e,t)=>{let n=Z();t.exports=(e,t)=>e.sort((e,r)=>n(e,r,t))})),se=/* @__PURE__ */ e(((e,t)=>{let n=Z();t.exports=(e,t)=>e.sort((e,r)=>n(r,e,t))})),Q=/* @__PURE__ */ e(((e,t)=>{let n=Y();t.exports=(e,t,r)=>n(e,t,r)>0})),ce=/* @__PURE__ */ e(((e,t)=>{let n=Y();t.exports=(e,t,r)=>n(e,t,r)<0})),le=/* @__PURE__ */ e(((e,t)=>{let n=Y();t.exports=(e,t,r)=>n(e,t,r)===0})),ue=/* @__PURE__ */ e(((e,t)=>{let n=Y();t.exports=(e,t,r)=>n(e,t,r)!==0})),de=/* @__PURE__ */ e(((e,t)=>{let n=Y();t.exports=(e,t,r)=>n(e,t,r)>=0})),et=/* @__PURE__ */ e(((e,t)=>{let n=Y();t.exports=(e,t,r)=>n(e,t,r)<=0})),tt=/* @__PURE__ */ e(((e,t)=>{let n=le(),r=ue(),i=Q(),a=de(),o=ce(),s=et();t.exports=(e,t,c,l)=>{switch(t){case`===`:return typeof e==`object`&&(e=e.version),typeof c==`object`&&(c=c.version),e===c;case`!==`:return typeof e==`object`&&(e=e.version),typeof c==`object`&&(c=c.version),e!==c;case``:case`=`:case`==`:return n(e,c,l);case`!=`:return r(e,c,l);case`>`:return i(e,c,l);case`>=`:return a(e,c,l);case`<`:return o(e,c,l);case`<=`:return s(e,c,l);default:throw TypeError(`Invalid operator: ${t}`)}}})),nt=/* @__PURE__ */ e(((e,t)=>{let n=B(),r=V(),{safeRe:i,t:a}=R();t.exports=(e,t)=>{if(e instanceof n)return e;if(typeof e==`number`&&(e=String(e)),typeof e!=`string`)return null;t||={};let o=null;if(!t.rtl)o=e.match(t.includePrerelease?i[a.COERCEFULL]:i[a.COERCE]);else{let n=t.includePrerelease?i[a.COERCERTLFULL]:i[a.COERCERTL],r;for(;(r=n.exec(e))&&(!o||o.index+o[0].length!==e.length);)o&&r.index+r[0].length===o.index+o[0].length||(o=r),n.lastIndex=r.index+r[1].length+r[2].length;n.lastIndex=-1}if(o===null)return null;let s=o[2],c=o[3]||`0`,l=o[4]||`0`,u=t.includePrerelease&&o[5]?`-${o[5]}`:``,d=t.includePrerelease&&o[6]?`+${o[6]}`:``;return r(`${s}.${c}.${l}${u}${d}`,t)}})),rt=/* @__PURE__ */ e(((e,t)=>{let n=V(),r=I(),i=B(),a=(e,t,n)=>{if(!r.RELEASE_TYPES.includes(t))return null;let i=o(e,n);return i&&s(i,t)},o=(e,t)=>{let r=e instanceof i?e.version:e;return n(r,t)},s=(e,t)=>{if(c(t))return e.version;switch(e.prerelease=[],t){case`major`:e.minor=0,e.patch=0;break;case`minor`:e.patch=0}return e.format()},c=e=>e.startsWith(`pre`);t.exports=a})),it=/* @__PURE__ */ e(((e,t)=>{t.exports=class{constructor(){this.max=1e3,this.map=/* @__PURE__ */ new Map}get(e){let t=this.map.get(e);if(t!==void 0)return this.map.delete(e),this.map.set(e,t),t}delete(e){return this.map.delete(e)}set(e,t){if(!this.delete(e)&&t!==void 0){if(this.map.size>=this.max){let e=this.map.keys().next().value;this.delete(e)}this.map.set(e,t)}return this}}})),$=/* @__PURE__ */ e(((e,t)=>{let n=/\s+/g;t.exports=class e{constructor(t,r){if(r=i(r),t instanceof e)return t.loose===!!r.loose&&t.includePrerelease===!!r.includePrerelease?t:new e(t.raw,r);if(t instanceof a)return this.raw=t.value,this.set=[[t]],this.formatted=void 0,this;if(this.options=r,this.loose=!!r.loose,this.includePrerelease=!!r.includePrerelease,this.raw=t.trim().replace(n,` `),this.set=this.raw.split(`||`).map(e=>this.parseRange(e.trim())).filter(e=>e.length),!this.set.length)throw TypeError(`Invalid SemVer Range: ${this.raw}`);if(this.set.length>1){let e=this.set[0];if(this.set=this.set.filter(e=>!_(e[0])),this.set.length===0)this.set=[e];else if(this.set.length>1){for(let e of this.set)if(e.length===1&&v(e[0])){this.set=[e];break}}}this.formatted=void 0}get range(){if(this.formatted===void 0){this.formatted=``;for(let e=0;e<this.set.length;e++){e>0&&(this.formatted+=`||`);let t=this.set[e];for(let e=0;e<t.length;e++)e>0&&(this.formatted+=` `),this.formatted+=t[e].toString().trim()}}return this.formatted}format(){return this.range}toString(){return this.range}parseRange(e){e=e.replace(g,``);let t=((this.options.includePrerelease&&m)|(this.options.loose&&h))+`:`+e,n=r.get(t);if(n)return n;let i=this.options.loose,s=i?c[u.HYPHENRANGELOOSE]:c[u.HYPHENRANGE];e=e.replace(s,A(this.options.includePrerelease)),o(`hyphen replace`,e),e=e.replace(c[u.COMPARATORTRIM],d),o(`comparator trim`,e),e=e.replace(c[u.TILDETRIM],f),o(`tilde trim`,e),e=e.replace(c[u.CARETTRIM],p),o(`caret trim`,e);let l=e.split(` `).map(e=>b(e,this.options)).join(` `).split(/\s+/).map(e=>k(e,this.options));i&&(l=l.filter(e=>(o(`loose invalid filter`,e,this.options),!!e.match(c[u.COMPARATORLOOSE])))),o(`range list`,l);let v=/* @__PURE__ */ new Map,y=l.map(e=>new a(e,this.options));for(let e of y){if(_(e))return[e];v.set(e.value,e)}v.size>1&&v.has(``)&&v.delete(``);let x=[...v.values()];return r.set(t,x),x}intersects(t,n){if(!(t instanceof e))throw TypeError(`a Range is required`);return this.set.some(e=>y(e,n)&&t.set.some(t=>y(t,n)&&e.every(e=>t.every(t=>e.intersects(t,n)))))}test(e){if(!e)return!1;if(typeof e==`string`)try{e=new s(e,this.options)}catch{return!1}for(let t=0;t<this.set.length;t++)if(j(this.set[t],e,this.options))return!0;return!1}};let r=new(it()),i=z(),a=at(),o=L(),s=B(),{safeRe:c,src:l,t:u,comparatorTrimReplace:d,tildeTrimReplace:f,caretTrimReplace:p}=R(),{FLAG_INCLUDE_PRERELEASE:m,FLAG_LOOSE:h}=I(),g=new RegExp(l[u.BUILD],`g`),_=e=>e.value===`<0.0.0-0`,v=e=>e.value===``,y=(e,t)=>{let n=!0,r=e.slice(),i=r.pop();for(;n&&r.length;)n=r.every(e=>i.intersects(e,t)),i=r.pop();return n},b=(e,t)=>(e=e.replace(c[u.BUILD],``),o(`comp`,e,t),e=T(e,t),o(`caret`,e),e=C(e,t),o(`tildes`,e),e=D(e,t),o(`xrange`,e),e=O(e,t),o(`stars`,e),e),x=e=>!e||e.toLowerCase()===`x`||e===`*`,S=(e,t,n)=>x(e)&&!x(t)||x(t)&&n&&!x(n),C=(e,t)=>e.trim().split(/\s+/).map(e=>w(e,t)).join(` `),w=(e,t)=>{let n=t.loose?c[u.TILDELOOSE]:c[u.TILDE],r=t.includePrerelease?`-0`:``;return e.replace(n,(t,n,i,a,s)=>{o(`tilde`,e,t,n,i,a,s);let c;return x(n)?c=``:x(i)?c=`>=${n}.0.0${r} <${+n+1}.0.0-0`:x(a)?c=`>=${n}.${i}.0${r} <${n}.${+i+1}.0-0`:s?(o(`replaceTilde pr`,s),c=`>=${n}.${i}.${a}-${s} <${n}.${+i+1}.0-0`):c=`>=${n}.${i}.${a} <${n}.${+i+1}.0-0`,o(`tilde return`,c),c})},T=(e,t)=>e.trim().split(/\s+/).map(e=>E(e,t)).join(` `),E=(e,t)=>{o(`caret`,e,t);let n=t.loose?c[u.CARETLOOSE]:c[u.CARET],r=t.includePrerelease?`-0`:``;return e.replace(n,(t,n,i,a,s)=>{o(`caret`,e,t,n,i,a,s);let c;return x(n)?c=``:x(i)?c=`>=${n}.0.0${r} <${+n+1}.0.0-0`:x(a)?c=n===`0`?`>=${n}.${i}.0${r} <${n}.${+i+1}.0-0`:`>=${n}.${i}.0${r} <${+n+1}.0.0-0`:s?(o(`replaceCaret pr`,s),c=n===`0`?i===`0`?`>=${n}.${i}.${a}-${s} <${n}.${i}.${+a+1}-0`:`>=${n}.${i}.${a}-${s} <${n}.${+i+1}.0-0`:`>=${n}.${i}.${a}-${s} <${+n+1}.0.0-0`):(o(`no pr`),c=n===`0`?i===`0`?`>=${n}.${i}.${a} <${n}.${i}.${+a+1}-0`:`>=${n}.${i}.${a} <${n}.${+i+1}.0-0`:`>=${n}.${i}.${a} <${+n+1}.0.0-0`),o(`caret return`,c),c})},D=(e,t)=>(o(`replaceXRanges`,e,t),e.split(/\s+/).map(e=>ee(e,t)).join(` `)),ee=(e,t)=>{e=e.trim();let n=t.loose?c[u.XRANGELOOSE]:c[u.XRANGE];return e.replace(n,(n,r,i,a,s,c)=>{if(o(`xRange`,e,n,r,i,a,s,c),S(i,a,s))return e;let l=x(i),u=l||x(a),d=u||x(s),f=d;return r===`=`&&f&&(r=``),c=t.includePrerelease?`-0`:``,l?n=r===`>`||r===`<`?`<0.0.0-0`:`*`:r&&f?(u&&(a=0),s=0,r===`>`?(r=`>=`,u?(i=+i+1,s=a=0):(a=+a+1,s=0)):r===`<=`&&(r=`<`,u?i=+i+1:a=+a+1),r===`<`&&(c=`-0`),n=`${r+i}.${a}.${s}${c}`):u?n=`>=${i}.0.0${c} <${+i+1}.0.0-0`:d&&(n=`>=${i}.${a}.0${c} <${i}.${+a+1}.0-0`),o(`xRange return`,n),n})},O=(e,t)=>(o(`replaceStars`,e,t),e.trim().replace(c[u.STAR],``)),k=(e,t)=>(o(`replaceGTE0`,e,t),e.trim().replace(c[t.includePrerelease?u.GTE0PRE:u.GTE0],``)),A=e=>(t,n,r,i,a,o,s,c,l,u,d,f)=>(n=x(r)?``:x(i)?`>=${r}.0.0${e?`-0`:``}`:x(a)?`>=${r}.${i}.0${e?`-0`:``}`:o?`>=${n}`:`>=${n}${e?`-0`:``}`,c=x(l)?``:x(u)?`<${+l+1}.0.0-0`:x(d)?`<${l}.${+u+1}.0-0`:f?`<=${l}.${u}.${d}-${f}`:e?`<${l}.${u}.${+d+1}-0`:`<=${c}`,`${n} ${c}`.trim()),j=(e,t,n)=>{for(let n=0;n<e.length;n++)if(!e[n].test(t))return!1;if(t.prerelease.length&&!n.includePrerelease){for(let n=0;n<e.length;n++)if(o(e[n].semver),e[n].semver!==a.ANY&&e[n].semver.prerelease.length>0){let r=e[n].semver;if(r.major===t.major&&r.minor===t.minor&&r.patch===t.patch)return!0}return!1}return!0}})),at=/* @__PURE__ */ e(((e,t)=>{let n=Symbol(`SemVer ANY`);t.exports=class e{static get ANY(){return n}constructor(t,i){if(i=r(i),t instanceof e){if(t.loose===!!i.loose)return t;t=t.value}t=t.trim().split(/\s+/).join(` `),s(`comparator`,t,i),this.options=i,this.loose=!!i.loose,this.parse(t),this.value=this.semver===n?``:this.operator+this.semver.version,s(`comp`,this)}parse(e){let t=this.options.loose?i[a.COMPARATORLOOSE]:i[a.COMPARATOR],r=e.match(t);if(!r)throw TypeError(`Invalid comparator: ${e}`);this.operator=r[1]===void 0?``:r[1],this.operator===`=`&&(this.operator=``),this.semver=r[2]?new c(r[2],this.options.loose):n}toString(){return this.value}test(e){if(s(`Comparator.test`,e,this.options.loose),this.semver===n||e===n)return!0;if(typeof e==`string`)try{e=new c(e,this.options)}catch{return!1}return o(e,this.operator,this.semver,this.options)}intersects(t,n){if(!(t instanceof e))throw TypeError(`a Comparator is required`);return this.operator===``?this.value===``||new l(t.value,n).test(this.value):t.operator===``?t.value===``||new l(this.value,n).test(t.semver):(n=r(n)).includePrerelease&&(this.value===`<0.0.0-0`||t.value===`<0.0.0-0`)||!n.includePrerelease&&(this.value.startsWith(`<0.0.0`)||t.value.startsWith(`<0.0.0`))?!1:!!(this.operator.startsWith(`>`)&&t.operator.startsWith(`>`)||this.operator.startsWith(`<`)&&t.operator.startsWith(`<`)||this.semver.version===t.semver.version&&this.operator.includes(`=`)&&t.operator.includes(`=`)||o(this.semver,`<`,t.semver,n)&&this.operator.startsWith(`>`)&&t.operator.startsWith(`<`)||o(this.semver,`>`,t.semver,n)&&this.operator.startsWith(`<`)&&t.operator.startsWith(`>`))}};let r=z(),{safeRe:i,t:a}=R(),o=tt(),s=L(),c=B(),l=$()})),ot=/* @__PURE__ */ e(((e,t)=>{let n=$();t.exports=(e,t,r)=>{try{t=new n(t,r)}catch{return!1}return t.test(e)}})),st=/* @__PURE__ */ e(((e,t)=>{let n=$();t.exports=(e,t)=>new n(e,t).set.map(e=>e.map(e=>e.value).join(` `).trim().split(` `))})),ct=/* @__PURE__ */ e(((e,t)=>{let n=B(),r=$();t.exports=(e,t,i)=>{let a=null,o=null,s=null;try{s=new r(t,i)}catch{return null}return e.forEach(e=>{s.test(e)&&(a&&o.compare(e)!==-1||(a=e,o=new n(a,i)))}),a}})),lt=/* @__PURE__ */ e(((e,t)=>{let n=B(),r=$();t.exports=(e,t,i)=>{let a=null,o=null,s=null;try{s=new r(t,i)}catch{return null}return e.forEach(e=>{s.test(e)&&(a&&o.compare(e)!==1||(a=e,o=new n(a,i)))}),a}})),ut=/* @__PURE__ */ e(((e,t)=>{let n=B(),r=$(),i=Q();t.exports=(e,t)=>{e=new r(e,t);let a=new n(`0.0.0`);if(e.test(a)||(a=new n(`0.0.0-0`),e.test(a)))return a;a=null;for(let t=0;t<e.set.length;++t){let r=e.set[t],o=null;r.forEach(e=>{let t=new n(e.semver.version);switch(e.operator){case`>`:t.prerelease.length===0?t.patch++:t.prerelease.push(0),t.raw=t.format();case``:case`>=`:(!o||i(t,o))&&(o=t);break;case`<`:case`<=`:break;
/* istanbul ignore next */
default:throw Error(`Unexpected operation: ${e.operator}`)}}),o&&(!a||i(a,o))&&(a=o)}return a&&e.test(a)?a:null}})),dt=/* @__PURE__ */ e(((e,t)=>{let n=$();t.exports=(e,t)=>{try{return new n(e,t).range||`*`}catch{return null}}})),en=/* @__PURE__ */ e(((e,t)=>{let n=B(),r=at(),{ANY:i}=r,a=$(),o=ot(),s=Q(),c=ce(),l=et(),u=de();t.exports=(e,t,d,f)=>{e=new n(e,f),t=new a(t,f);let p,m,h,g,_;switch(d){case`>`:p=s,m=l,h=c,g=`>`,_=`>=`;break;case`<`:p=c,m=u,h=s,g=`<`,_=`<=`;break;default:throw TypeError(`Must provide a hilo val of "<" or ">"`)}if(o(e,t,f))return!1;for(let n=0;n<t.set.length;++n){let a=t.set[n],o=null,s=null;if(a.forEach(e=>{e.semver===i&&(e=new r(`>=0.0.0`)),o||=e,s||=e,p(e.semver,o.semver,f)?o=e:h(e.semver,s.semver,f)&&(s=e)}),o.operator===g||o.operator===_||(!s.operator||s.operator===g)&&m(e,s.semver)||s.operator===_&&h(e,s.semver))return!1}return!0}})),tn=/* @__PURE__ */ e(((e,t)=>{let n=en();t.exports=(e,t,r)=>n(e,t,`>`,r)})),nn=/* @__PURE__ */ e(((e,t)=>{let n=en();t.exports=(e,t,r)=>n(e,t,`<`,r)})),rn=/* @__PURE__ */ e(((e,t)=>{let n=$();t.exports=(e,t,r)=>(e=new n(e,r),t=new n(t,r),e.intersects(t,r))})),an=/* @__PURE__ */ e(((e,t)=>{let n=ot(),r=Y();t.exports=(e,t,i)=>{let a=[],o=null,s=null,c=e.sort((e,t)=>r(e,t,i));for(let e of c)n(e,t,i)?(s=e,o||=e):(s&&a.push([o,s]),o=s=null);o&&a.push([o,null]);let l=[];for(let[e,t]of a)e===t?l.push(e):!t&&e===c[0]?l.push(`*`):t?e===c[0]?l.push(`<=${t}`):l.push(`${e} - ${t}`):l.push(`>=${e}`);let u=l.join(` || `),d=typeof t.raw==`string`?t.raw:String(t);return u.length<d.length?u:t}})),on=/* @__PURE__ */ e(((e,t)=>{let n=$(),r=at(),{ANY:i}=r,a=ot(),o=Y(),s=(e,t,r={})=>{if(e===t)return!0;e=new n(e,r),t=new n(t,r);let i=!1;e:for(let n of e.set){for(let e of t.set){let t=u(n,e,r);if(i||=t!==null,t)continue e}if(i)return!1}return!0},c=[new r(`>=0.0.0-0`)],l=[new r(`>=0.0.0`)],u=(e,t,n)=>{if(e===t)return!0;if(e.length===1&&e[0].semver===i){if(t.length===1&&t[0].semver===i)return!0;e=n.includePrerelease?c:l}if(t.length===1&&t[0].semver===i){if(n.includePrerelease)return!0;t=l}let r=/* @__PURE__ */ new Set,s,u,p;for(let t of e)t.operator===`>`||t.operator===`>=`?s=d(s,t,n):t.operator===`<`||t.operator===`<=`?u=f(u,t,n):r.add(t.semver);if(r.size>1||s&&u&&((p=o(s.semver,u.semver,n))>0||p===0&&(s.operator!==`>=`||u.operator!==`<=`)))return null;for(let e of r){if(s&&!a(e,String(s),n)||u&&!a(e,String(u),n))return null;for(let r of t)if(!a(e,String(r),n))return!1;return!0}let m,h,g,_,v=u&&!n.includePrerelease&&u.semver.prerelease.length?u.semver:!1,y=s&&!n.includePrerelease&&s.semver.prerelease.length?s.semver:!1;v&&v.prerelease.length===1&&u.operator===`<`&&v.prerelease[0]===0&&(v=!1);for(let e of t){if(_=_||e.operator===`>`||e.operator===`>=`,g=g||e.operator===`<`||e.operator===`<=`,s){if(y&&e.semver.prerelease&&e.semver.prerelease.length&&e.semver.major===y.major&&e.semver.minor===y.minor&&e.semver.patch===y.patch&&(y=!1),e.operator===`>`||e.operator===`>=`){if((m=d(s,e,n))===e&&m!==s)return!1}else if(s.operator===`>=`&&!e.test(s.semver))return!1}if(u){if(v&&e.semver.prerelease&&e.semver.prerelease.length&&e.semver.major===v.major&&e.semver.minor===v.minor&&e.semver.patch===v.patch&&(v=!1),e.operator===`<`||e.operator===`<=`){if((h=f(u,e,n))===e&&h!==u)return!1}else if(u.operator===`<=`&&!e.test(u.semver))return!1}if(!e.operator&&(u||s)&&p!==0)return!1}return!(s&&g&&!u&&p!==0||u&&_&&!s&&p!==0||y||v)},d=(e,t,n)=>{if(!e)return t;let r=o(e.semver,t.semver,n);return r>0?e:r<0||t.operator===`>`&&e.operator===`>=`?t:e},f=(e,t,n)=>{if(!e)return t;let r=o(e.semver,t.semver,n);return r<0?e:r>0||t.operator===`<`&&e.operator===`<=`?t:e};t.exports=s})),sn=/* @__PURE__ */ t((/* @__PURE__ */ e(((e,t)=>{let n=R(),r=I(),i=B(),a=re();t.exports={parse:V(),valid:H(),clean:U(),inc:W(),diff:ie(),major:G(),minor:K(),patch:q(),prerelease:J(),compare:Y(),rcompare:ae(),compareLoose:X(),compareBuild:Z(),sort:oe(),rsort:se(),gt:Q(),lt:ce(),eq:le(),neq:ue(),gte:de(),lte:et(),cmp:tt(),coerce:nt(),truncate:rt(),Comparator:at(),Range:$(),satisfies:ot(),toComparators:st(),maxSatisfying:ct(),minSatisfying:lt(),minVersion:ut(),validRange:dt(),outside:en(),gtr:tn(),ltr:nn(),intersects:rn(),simplifyRange:an(),subset:on(),SemVer:i,re:n.re,src:n.src,tokens:n.t,SEMVER_SPEC_VERSION:r.SEMVER_SPEC_VERSION,RELEASE_TYPES:r.RELEASE_TYPES,compareIdentifiers:a.compareIdentifiers,rcompareIdentifiers:a.rcompareIdentifiers}})))(),1);let cn=`@morphable/lib/`;function ln(e,t){return`${cn}${e}/${t}`}function un(e){return ln(e,`manifest.json`)}function dn(e){return e.split(`/`,e.startsWith(`@`)?2:1).join(`/`)}function er(e,t,n=`https://esm.sh`){let r=dn(e),i=t[r];if(i===void 0)return;let a=Object.keys(t).filter(e=>e!==r).sort();return`${n}/${r}@${i}${e.slice(r.length)}?target=es2022${a.length?`&external=${a.join(`,`)}`:``}`}function tr(e,t){let n={},r={},i={},a=(e,o,s)=>{for(let[c,l]of Object.entries(e)){if(!c.startsWith(`@morphable/lib/`)){if(n[c]!==void 0&&n[c]!==l)throw Error(`${c} is needed in versions ${n[c]} (by ${r[c]}) and ${l} (by ${o})`);n[c]=l,r[c]=o;continue}let e=c.slice(15);if(s.includes(e))throw Error(`Libraries depend on each other: ${[...s,e].join(` → `)}`);let u=t(e);if(u===void 0)throw Error(`${o} needs the library ${e}, which is not installed`);let d=JSON.parse(u);if(!sn.default.satisfies(d.version,l))throw Error(`${o} needs the library ${e} in version ${l}, but ${d.version} is installed`);i[e]=d,a(d.dependencies??{},`the library ${e}`,[...s,e])}};return a(e,`the plugin`,[]),{packages:n,libraries:i}}function nr(e,t){let[n=``,...r]=e.slice(15).split(`/`),i=t[n];if(!i)return{problem:`Cannot import "${e}": add "${cn}${n}" to "dependencies" in the manifest, with a version range`};let a=[`.`,...r].join(`/`),o=i.exports?.[a];if(o===void 0){let t=Object.keys(i.exports??{}).map(e=>`"${cn}${n}${e.slice(1)}"`);return{problem:`Cannot import "${e}": ${n} exports ${t.length?t.join(`, `):`nothing`}`}}return{key:ln(n,o)}}async function rr(e){let t=await fetch(e);if(!t.ok)throw Error(`${e} answered ${t.status}`);return t.text()}let ir=`files`,ar=`morphable`,or=`libraries`,sr={".ts":`ts`,".tsx":`tsx`,".js":`js`,".jsx":`jsx`};function cr(e){return/\.[^./]+$/.exec(e)?.[0]??``}function lr(e,t,n){let r=new URL(n,`file:///${t}`).pathname.slice(1),i=r.replace(/\.js(x?)$/,`.ts$1`);return[r,...Object.keys(sr).map(e=>`${r}${e}`),i].find(e)}function ur(e){return ln(e.slice(15).split(`/`)[0],``)}function dr(e,t,n,r,i){let{files:a}=e;return{name:`morphable-imports`,setup(o){o.onResolve({filter:/.*/},r=>{let i=r.path;if(r.kind===`entry-point`)return{path:i,namespace:ir};if(r.namespace===`npm`){if(/^(\.|\/|https?:)/.test(i))return{path:new URL(i,r.importer).href,namespace:`npm`};let n=er(i,t.packages,e.cdn);return n?{path:n,namespace:`npm`}:{errors:[{text:`${r.importer} imports "${i}", which the CDN did not resolve`}]}}if(i.startsWith(`.`)&&r.namespace===or){let e=lr(n.has,r.importer,i);return e?.startsWith(ur(r.importer))?{path:e,namespace:or}:{errors:[{text:`Cannot import "${i}": the library has no such file`}]}}if(i.startsWith(`.`)){let e=r.namespace===ir?lr(e=>e in a,r.importer,i):void 0;return e?{path:e,namespace:ir}:{errors:[{text:`Cannot import "${i}": the plugin has no such file`}]}}if(i===`@morphable/sdk`&&e.mode===`plugin`||i.startsWith(`@morphable/kinds/`))return{path:i,namespace:ar};if(i.startsWith(`@morphable/ext/`)&&e.mode===`plugin`)return i in e.modules?{path:i,namespace:ar}:{errors:[{text:`Unknown API extension module "${i}"`}]};if(e.mode===`sandbox`)return{errors:[{text:`Cannot import "${i}": only "@morphable/kinds/<id>" is available`}]};if(i.startsWith(`@morphable/lib/`)){let e=nr(i,t.libraries);return`key`in e?{path:e.key,namespace:or}:{errors:[{text:e.problem}]}}let o=er(i,t.packages,e.cdn);return o?{path:o,namespace:`npm`}:{errors:[{text:`Cannot import "${i}": add "${dn(i)}" to "dependencies" in the manifest, with an exact version`}]}}),o.onLoad({filter:/.*/,namespace:ir},e=>{let t=a[e.path];return t===void 0?{errors:[{text:`The plugin has no file "${e.path}"`}]}:{contents:t,loader:sr[cr(e.path)]??`ts`}}),o.onLoad({filter:/.*/,namespace:ar},t=>({contents:t.path===`@morphable/sdk`?`export {};
`:e.modules[t.path]??`export {};
`,loader:`ts`})),o.onLoad({filter:/.*/,namespace:or},e=>{let t=n.read(e.path);return t===void 0?{errors:[{text:`${e.path} is not a file of its library`}]}:{contents:t,loader:sr[cr(e.path)]??`ts`}}),o.onLoad({filter:/.*/,namespace:`npm`},async e=>(i[e.path]=await r(e.path),{contents:i[e.path],loader:`js`}))}}}function ei(e){let{location:t}=e;if(!t)return{message:e.text};let n=t.file.replace(RegExp(`^(${ir}|${or}|npm):`),``);return{message:e.text,file:n,line:t.line,column:t.column+1,lineText:t.lineText}}async function ti(e,t,n=rr){let r={},i=!1,{locked:a}=t,o=a??t.libraries??{},s=e=>(o[e]===void 0?i||=a!==void 0:r[e]=o[e],o[e]),c=async e=>{if(!a)return n(e);if(a[e]!==void 0)return a[e];throw i=!0,Error(`${e} is not in the plugin's lock`)},l=e=>{let t=e.errors;return Array.isArray(t)&&t.length?{ok:!1,errors:t.map(ei),unlocked:i}:{ok:!1,errors:[{message:e instanceof Error?e.message:String(e)}],unlocked:i}};try{let n=tr(t.mode===`plugin`?t.dependencies??{}:{},e=>s(un(e))),i=await e.build({entryPoints:[t.entry],bundle:!0,write:!1,format:`esm`,target:`es2022`,platform:`browser`,jsx:`automatic`,logLevel:`silent`,plugins:[dr(t,n,{has:e=>e in o,read:s},c,r)]});return i.errors.length?l(i):{ok:!0,code:i.outputFiles[0].text,modules:r}}catch(e){return l(e)}}let ni;_({async compile(e){return await(ni??=F.initialize({wasmURL:ne,worker:!1})),ti(F,e)}})})();