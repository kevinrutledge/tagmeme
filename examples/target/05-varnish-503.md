Do not cache errors by default. A 503 response from `billing-api` stayed in Varnish for 300 seconds because the upstream header omitted `Cache-Control: no-store`. Customers saw stale failures long after the pod recovered.

Adding a status check in `vcl_backend_response` stopped 5xx caching immediately.
