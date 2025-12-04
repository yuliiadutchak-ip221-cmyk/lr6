const express = require('express');
const bodyParser = require('body-parser');
const cors = require('cors');
const tf = require('@tensorflow/tfjs');
const fs = require('fs/promises');
const path = require('path');

const MODEL_DIR = path.join(__dirname, 'model');
const MODEL_JSON_PATH = path.join(MODEL_DIR, 'model.json');
const WEIGHTS_PATH = path.join(MODEL_DIR, 'weights.bin');
const PORT = process.env.PORT || 4000;

async function loadModelFromDisk() {
  const loadHandler = {
    load: async () => {
      const [modelJSON, weightData] = await Promise.all([
        fs.readFile(MODEL_JSON_PATH, 'utf8'),
        fs.readFile(WEIGHTS_PATH),
      ]);

      const parsed = JSON.parse(modelJSON);
      return {
        modelTopology: parsed.modelTopology,
        weightSpecs: parsed.weightSpecs,
        trainingConfig: parsed.trainingConfig,
        weightData: weightData.buffer.slice(
          weightData.byteOffset,
          weightData.byteOffset + weightData.byteLength
        ),
      };
    },
  };

  return tf.loadLayersModel(loadHandler);
}

async function main() {
  const app = express();
  app.use(bodyParser.json());
  app.use(cors());

  console.log('Loading model...');
  const modelPromise = loadModelFromDisk();

  app.get('/', (_req, res) => {
    res.json({ message: 'TF.js API активний. Використовуйте /health або POST /predict з {"data": [[x1, x2], ...]}' });
  });

  app.get('/health', (_req, res) => {
    res.json({ status: 'ok' });
  });

  app.post('/predict', async (req, res) => {
    try {
      const payload = req.body.data;

      if (!Array.isArray(payload) || !Array.isArray(payload[0])) {
        return res.status(400).json({ error: 'data must be a 2D array, e.g. [[0.5, 1], [1, 0]]' });
      }

      const model = await modelPromise;
      const input = tf.tensor2d(payload);
      const prediction = model.predict(input);
      const scores = Array.from(prediction.dataSync());

      res.json({ prediction: scores });
    } catch (err) {
      console.error(err);
      res.status(500).json({ error: 'Prediction failed' });
    }
  });

  app.listen(PORT, () => {
    console.log(`Server listening on http://localhost:${PORT}`);
  });
}

main().catch((err) => {
  console.error('Server failed to start', err);
  process.exit(1);
});
