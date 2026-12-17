# API rate limits

The Northwind REST API enforces per-token rate limits. Free plan tokens may make 60 requests per minute. Team plan tokens may make 600 requests per minute. Enterprise tokens may make 3,000 requests per minute, and higher limits can be negotiated.

When a limit is exceeded the API returns HTTP 429 with a Retry-After header in seconds. Clients should back off exponentially. Uploads larger than 100 MB must use the multipart upload endpoint, which accepts parts between 5 MB and 5 GB.
