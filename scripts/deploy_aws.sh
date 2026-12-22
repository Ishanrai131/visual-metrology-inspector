#!/usr/bin/env bash
# Deploy the Phase 4 AWS backend (S3 + DynamoDB + Lambda + SNS + edge IAM user).
#
# Prerequisites: AWS CLI v2 with administrator credentials (aws sts get-caller-identity).
#
# Usage:
#   BUCKET_NAME=metrology-defect-captures-yourname \
#   ALERT_EMAIL=you@example.com \
#   SLACK_WEBHOOK_URL=https://hooks.slack.com/services/... \
#   ./scripts/deploy_aws.sh
set -euo pipefail

STACK_NAME="${STACK_NAME:-visual-metrology}"
BUCKET_NAME="${BUCKET_NAME:-metrology-defect-captures-your-name}"
TABLE_NAME="${TABLE_NAME:-InspectionTelemetry}"
ALERT_EMAIL="${ALERT_EMAIL:-}"
SLACK_WEBHOOK_URL="${SLACK_WEBHOOK_URL:-}"
RETENTION_DAYS="${RETENTION_DAYS:-30}"
REGION="${AWS_REGION:-us-east-1}"
FUNCTION_NAME="visual-metrology-defect-handler"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "$BUCKET_NAME" == *your-name* ]]; then
  echo "Set BUCKET_NAME to a globally unique name first, e.g. metrology-defect-captures-yourname" >&2
  exit 1
fi

mkdir -p "$ROOT_DIR/build"
(cd "$ROOT_DIR/infrastructure" && zip -q -j "$ROOT_DIR/build/lambda.zip" lambda_function.py)

echo "==> Deploying stack $STACK_NAME in $REGION"
aws cloudformation deploy \
  --region "$REGION" \
  --stack-name "$STACK_NAME" \
  --template-file "$ROOT_DIR/infrastructure/template.yaml" \
  --parameter-overrides \
    BucketName="$BUCKET_NAME" \
    TableName="$TABLE_NAME" \
    AlertEmail="$ALERT_EMAIL" \
    SlackWebhookUrl="$SLACK_WEBHOOK_URL" \
    RetentionDays="$RETENTION_DAYS" \
  --capabilities CAPABILITY_NAMED_IAM

echo "==> Uploading the Lambda code"
aws lambda update-function-code \
  --region "$REGION" \
  --function-name "$FUNCTION_NAME" \
  --zip-file "fileb://$ROOT_DIR/build/lambda.zip" > /dev/null
aws lambda wait function-updated --region "$REGION" --function-name "$FUNCTION_NAME"

echo "==> Stack outputs"
aws cloudformation describe-stacks \
  --region "$REGION" \
  --stack-name "$STACK_NAME" \
  --query "Stacks[0].Outputs" \
  --output table

cat <<EOF

Next steps:
  1. Create an access key for IAM user visual-metrology-edge (console or:
     aws iam create-access-key --user-name visual-metrology-edge).
  2. Export these on the edge device (never commit them):
       export AWS_S3_BUCKET=$BUCKET_NAME
       export AWS_REGION=$REGION
       export AWS_ACCESS_KEY_ID=...
       export AWS_SECRET_ACCESS_KEY=...
  3. Confirm the SNS email subscription if ALERT_EMAIL was set.
EOF
