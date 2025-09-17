# AWS Deployment Quickstart

These steps assume you want to run the FastAPI application behind `web_app.py` as a container on AWS (ECS/Fargate, EC2, or App Runner). Adapt credentials and networking to match your account.

## 1. Build the container locally

```bash
# from the project root
docker build -f Dockerfile.web -t weather-forecasting-web:latest .
```

To run it locally:

```bash
export ANALYTICS_DB_URL="postgresql+psycopg2://user:password@host:5432/db"
docker run --rm -p 8000:8000 \
  -e ANALYTICS_DB_URL="$ANALYTICS_DB_URL" \
  weather-forecasting-web:latest
```

## 2. Push to Amazon ECR

```bash
AWS_REGION=eu-central-1
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
REPO_NAME=weather-forecasting-web

aws ecr create-repository --repository-name "$REPO_NAME" --region "$AWS_REGION"
aws ecr get-login-password --region "$AWS_REGION" | \
  docker login --username AWS --password-stdin "$ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"

docker tag weather-forecasting-web:latest "$ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$REPO_NAME:latest"
docker push "$ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$REPO_NAME:latest"
```

## 3. Run on AWS

- **ECS Fargate**: create a task definition with the pushed image, set container port `8000`, and supply `ANALYTICS_DB_URL` (and any other secrets) via AWS Secrets Manager or SSM Parameter Store. Attach the task to a service behind an Application Load Balancer.
- **App Runner**: create a service from the ECR image, define runtime env vars, and map port `8000`. App Runner handles load balancing automatically.
- **EC2 / Elastic Beanstalk**: provision an instance (or environment), install Docker, and run the same `docker run` command as above.

## 4. Observability and scaling

- Use CloudWatch Logs by adding a log driver section to your ECS task definition or piping container stdout/stderr when using EC2.
- Configure auto-scaling on ECS services with target tracking on CPU or request count.
- Consider placing a cache layer (e.g., ElastiCache) if request volume increases; the FastAPI layer is stateless by design.

## 5. Security check-list

- Store secrets (database credentials, API keys) in AWS Secrets Manager and inject them as environment variables at runtime.
- Restrict inbound traffic to the load balancer and keep the service in private subnets with NAT access for outbound requests if required.
- Enable HTTPS termination at the load balancer (ACM certificate) and redirect HTTP to HTTPS from the FastAPI layer if needed.

## 6. CI/CD hint

To automate builds and pushes, add a GitHub Actions workflow or AWS CodeBuild project that runs `docker build`, `docker tag`, and `docker push` whenever you push to your deployment branch.
