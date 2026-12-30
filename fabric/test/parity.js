const { score } = require('../chaincode/score');
const cases = JSON.parse(require('fs').readFileSync(0));
console.log(JSON.stringify(cases.map(c => score(c, [0.4, 0.1, 0.2, 0.0, 0.3]))));
