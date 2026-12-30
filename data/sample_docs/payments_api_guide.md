# Payments API Integration Guide

## Idempotency Keys
Every payment creation request (`POST /v1/payments`) must include a unique `Idempotency-Key` header. If the client retries a request due to a network timeout, the server returns the original response instead of creating a duplicate charge. Idempotency keys are stored for 24 hours.

## Webhook Retries
Webhook events are delivered asynchronously over HTTPS. If a merchant endpoint returns a non-2xx HTTP status or times out after 5 seconds, the dispatcher retries with exponential backoff: 1 minute, 5 minutes, 30 minutes, 2 hours, and 6 hours before moving the event to the dead-letter queue.

## Rate Limits
Sandbox environments allow 60 requests per minute per API key. Production environments default to 600 requests per minute with burst protection. Clients receiving HTTP 429 must honor the `Retry-After` response header.

## Settlement Cutoffs
Domestic bank transfers initiated before 17:00 UTC settle on the same business day. Cross-border settlements generally require 1 to 3 business days depending on destination currency clearing rails and compliance screening.
