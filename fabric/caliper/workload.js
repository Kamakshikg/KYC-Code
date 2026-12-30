'use strict';
const { WorkloadModuleBase } = require('@hyperledger/caliper-core');

class Workload extends WorkloadModuleBase {
  async initializeWorkloadModule(workerIndex, totalWorkers, roundIndex, args, sut, context) {
    await super.initializeWorkloadModule(workerIndex, totalWorkers, roundIndex, args, sut, context);
    this.count = 0;
    this.run = `${Date.now()}_${roundIndex}_${workerIndex}`;
  }

  results(n) {
    const ids = [...Array(n).keys()].sort(() => Math.random() - 0.5).slice(0, 3);
    return JSON.stringify(ids.map(i => {
      const g = Math.random() < 0.9 ? 1 : 0, c = Math.random() < 0.95 ? 1 : 0;
      return [i, c, g, g && !c ? 1 : 0, 0.5 + Math.random()];
    }));
  }

  async submitTransaction() {
    const { op, n } = this.roundArguments;
    const id = `${this.run}_${this.count++}`;
    const call = {
      init: ['InitValidators', [String(n)]],
      record: ['RecordCase', [id, 'approve']],
      select: ['SelectValidators', [id, String(n)]],
      update: ['UpdateScores', [String(n), this.results(n)]],
      append: ['AppendOutcome', [String(n), id, this.results(n)]]
    }[op];
    await this.sutAdapter.sendRequests({
      contractId: 'kyccs', contractFunction: call[0], contractArguments: call[1], readOnly: false
    });
  }
}
module.exports.createWorkloadModule = () => new Workload();
