# Platform Security Controls

## Authentication and Token Rotation
All production API requests require OAuth 2.0 bearer tokens signed with RS256. Short-lived access tokens expire after 15 minutes and must be rotated automatically by client services. Static secrets must never be committed to source control.

## PII Masking and Data Retention
Cardholder primary account numbers (PAN) and government ID numbers must be tokenized at ingress and masked in application logs. Raw payment logs are retained for 90 days in encrypted hot storage and archived for 7 years to satisfy audit obligations.

## Signature Verification
Merchants must verify the `X-Webhook-Signature` HMAC-SHA256 header using the raw request body and a constant-time comparison function before processing any event payload. Requests older than 5 minutes should be rejected to prevent replay attacks.

## Incident Response SLA
Severity-1 security incidents involving active data exposure or unauthorized fund movement require initial triage within 15 minutes and stakeholder notification within 1 hour of detection.
