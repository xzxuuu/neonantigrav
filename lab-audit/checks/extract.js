// pull named functions / constant blocks verbatim out of a lab page
const fs=require('fs');
exports.page=f=>fs.readFileSync(__dirname+'/../../labs/'+f,'utf8');
exports.fn=(src,name)=>{const i=src.indexOf('function '+name+'(');if(i<0)throw name;let d=0,j=src.indexOf('{',src.indexOf(')',i));for(;j<src.length;j++){if(src[j]==='{')d++;else if(src[j]==='}'&&--d===0)break;}return src.slice(i,j+1);};
exports.between=(src,a,b)=>{const i=src.indexOf(a),j=src.indexOf(b,i);if(i<0||j<0)throw a;return src.slice(i,j);};
