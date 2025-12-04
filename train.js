const tf = require('@tensorflow/tfjs');
const fs = require('fs/promises');
const path = require('path');

const MODEL_DIR = path.join(__dirname, 'model');
const MODEL_JSON_PATH = path.join(MODEL_DIR, 'model.json');
const WEIGHTS_PATH = path.join(MODEL_DIR, 'weights.bin');

// Saves the model using a custom IO handler so we don't need tfjs-node's filesystem helpers.
async function saveModel(model) {
  const saveHandler = tf.io.withSaveHandler(async (artifacts) => {
    await fs.mkdir(MODEL_DIR, { recursive: true });

    const modelJSON = {
      modelTopology: artifacts.modelTopology,
      trainingConfig: artifacts.trainingConfig,
      weightSpecs: artifacts.weightSpecs,
    };

    await fs.writeFile(MODEL_JSON_PATH, JSON.stringify(modelJSON));
    await fs.writeFile(WEIGHTS_PATH, Buffer.from(artifacts.weightData));

    return {
      modelArtifactsInfo: {
        dateSaved: new Date(),
        modelTopologyType: 'JSON',
        modelTopologyBytes: JSON.stringify(artifacts.modelTopology || {}).length,
        weightSpecsBytes: JSON.stringify(artifacts.weightSpecs || {}).length,
        weightDataBytes: artifacts.weightData ? artifacts.weightData.byteLength : 0,
      },
    };
  });

  await model.save(saveHandler);
}

async function train() {
  const model = tf.sequential();
  model.add(tf.layers.dense({ units: 8, activation: 'relu', inputShape: [2] }));
  model.add(tf.layers.dense({ units: 4, activation: 'relu' }));
  model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));

  model.compile({
    optimizer: tf.train.adam(0.01),
    loss: 'binaryCrossentropy',
    metrics: ['accuracy'],
  });

  // Simple numeric dataset: classify whether the sum of inputs is >= 1.
  const xs = tf.tensor2d([
    [0, 0],
    [0, 0.25],
    [0, 0.75],
    [0, 1],
    [0.5, 0],
    [0.5, 0.5],
    [0.5, 1],
    [1, 0],
    [1, 0.25],
    [1, 0.75],
    [1, 1],
    [1.25, 0.25],
    [1.5, 0],
    [1.5, 0.5],
  ]);
  const ys = tf.tensor2d([
    [0],
    [0],
    [1],
    [1],
    [0],
    [1],
    [1],
    [0],
    [1],
    [1],
    [1],
    [1],
    [1],
    [1],
  ]);

  const history = await model.fit(xs, ys, {
    epochs: 250,
    shuffle: true,
    verbose: 0,
  });

  const finalAcc = history.history.acc ? history.history.acc.slice(-1)[0] : history.history.accuracy.slice(-1)[0];
  console.log(`Training finished. Final accuracy: ${(finalAcc * 100).toFixed(2)}%`);

  await saveModel(model);
  console.log(`Model saved to ${MODEL_DIR}`);
}

train().catch((err) => {
  console.error(err);
  process.exit(1);
});
