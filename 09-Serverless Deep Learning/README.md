# Homework 9: Serverless Deep Learning

Packaging the checksummed ONNX hair-classifier model behind an AWS Lambda-compatible handler and verifying identical predictions locally and inside the Lambda Docker container.

## Summary of Answers

| Question | Answer |
|---|---|
| **Q1. Output name** | `output` |
| **Q2. Target size** | `200x200` |
| **Q3. First normalized R value** | `-1.056` |
| **Q4. Local inference probability** | `0.728` |
| **Q5. Lambda base image** | `public.ecr.aws/lambda/python:3.13` |
| **Q6. Container inference probability** | `0.728` |

## Setup & Local Verification (Q1–Q4)

Download the checksummed model assets (`hair_classifier_v1.onnx`, `hair_classifier_v1.onnx.data`, and `sample.jpeg`) as specified in `asset_manifest.json`, then install the pinned dependencies in a Python 3.13 virtual environment:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python homework.py
python smoke_test.py
```

## Docker Container Verification (Q5–Q6)

Build and start the AWS Lambda container (`public.ecr.aws/lambda/python:3.13`):

```bash
docker build -t mlzoomcamp-2026-serverless .
docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless
```

In a second terminal, invoke the container:

```bash
curl -s \
  -XPOST 'http://localhost:9000/2015-03-31/functions/function/invocations' \
  -H 'Content-Type: application/json' \
 -d '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}' 
```

Observed output:

```json
{"statusCode": 200, "headers": {"Content-Type": "application/json"}, "body": "{\"straight_probability\": 0.727697, \"straight\": true}"}
```

`0.727697` rounds to **`0.728`**, matching local ONNX Runtime inference (Q4).