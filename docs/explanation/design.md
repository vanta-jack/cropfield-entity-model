# Explanation: why the model is built this way

**Two stages.** A detector trained only on drone fields will still draw boxes on a selfie. A separate relevance gate, fitted only on drone-field embeddings, rejects anything that isn't a low-altitude drone view before the detector runs.

**Gate methods.** Mahalanobis distance, cosine distance to the nearest k-means centroid, and a one-class SVM are fitted on the same embeddings. They are compared on in-domain pass rate and off-topic rejection over the same test split. Off-topic images (selfies, COCO photos, agricultural close-ups) are used only for testing, never for fitting.

**Grouped split.** SARD tiles cut from one photo, and consecutive WAID frames, are near-duplicates. They are kept in the same split so test scores aren't inflated by leakage.

**640 px.** SARD tiles are 640×640 and most WAID images are around 600–640 px, so training at a higher resolution would only upsample them.

**ONNX inside a pickle.** The instructor requires a `.p` file. Storing both networks as ONNX bytes keeps that file loadable without PyTorch, and under GitHub's 100 MB limit.
