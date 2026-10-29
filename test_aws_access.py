import json

import boto3

policy = json.dumps({"Version": "2012-10-17",
                     "Statement": [{"Effect": "Allow", "Action": "s3:GetObject", "Resource": "*"}]})
try:
    result = boto3.client("iam").simulate_custom_policy(PolicyInputList=[policy], ActionNames=["s3:GetObject"])
    print("OK, the simulator works:", result["EvaluationResults"][0]["EvalDecision"])
except Exception as error:
    print("NOT ALLOWED:", type(error).__name__, error)
