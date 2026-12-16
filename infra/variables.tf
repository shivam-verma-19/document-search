variable "aws_region" {
  description = "AWS region"
  default     = "ap-south-1"
}

variable "project_name" {
  description = "Project name"
  default     = "rag-platform"
}

variable "frontend_origin" {
  description = "Frontend origin allowed for Cognito callbacks and API CORS"
  type        = string
  default     = "https://document-search.amplify.app"
}

variable "local_frontend_origin" {
  description = "Local frontend origin allowed for Cognito callbacks and sign-out"
  type        = string
  default     = "http://localhost:3000"
}

variable "s3_bucket_name" {
  description = "S3 bucket for uploads"
  default     = "rag-pipeline-upload-bucket"
}

variable "lambda_zip_path" {
  default = "../backend/deployment.zip"
}

variable "alert_email" {
  description = "Email for CloudWatch alerts"
  type        = string
  default     = "shlok.shivam0227@gmail.com"
}

variable "gemini_api_key" {
  description = "Gemini API key stored in Secrets Manager"
  type        = string
  sensitive   = true
}

variable "api_provisioned_concurrency" {
  description = "Number of API Lambda execution environments kept warm"
  type        = number
  default     = 0

  validation {
    condition     = var.api_provisioned_concurrency >= 0
    error_message = "api_provisioned_concurrency must be zero or greater."
  }
}
