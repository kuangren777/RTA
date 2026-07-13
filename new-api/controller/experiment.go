package controller

import (
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"strings"

	"github.com/gin-gonic/gin"
)

// experimentRunnerURL is the base URL of the Python experiment-runner service.
// Override with EXPERIMENT_RUNNER_URL (default the compose service name).
func experimentRunnerURL() string {
	u := os.Getenv("EXPERIMENT_RUNNER_URL")
	if u == "" {
		u = "http://experiment-runner:8077"
	}
	return strings.TrimRight(u, "/")
}

// ExperimentProxy reverse-proxies /api/experiment/* to the experiment-runner,
// stripping the /api/experiment prefix. Access is gated upstream by
// middleware.ExperimentGroupAuth.
func ExperimentProxy(c *gin.Context) {
	target, err := url.Parse(experimentRunnerURL())
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"success": false, "message": "invalid EXPERIMENT_RUNNER_URL"})
		return
	}
	sub := c.Param("proxyPath")
	if sub == "" {
		sub = "/"
	}
	rawQuery := c.Request.URL.RawQuery
	proxy := &httputil.ReverseProxy{
		Director: func(req *http.Request) {
			req.URL.Scheme = target.Scheme
			req.URL.Host = target.Host
			req.Host = target.Host
			req.URL.Path = sub
			req.URL.RawQuery = rawQuery
		},
	}
	proxy.ServeHTTP(c.Writer, c.Request)
}
