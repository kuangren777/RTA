package middleware

import (
	"net/http"
	"os"

	"github.com/gin-gonic/gin"
)

// ExperimentGroup returns the user group allowed to access the RTA
// experiment console. Defaults to "exp"; override with EXPERIMENT_GROUP.
func ExperimentGroup() string {
	g := os.Getenv("EXPERIMENT_GROUP")
	if g == "" {
		g = "exp"
	}
	return g
}

// ExperimentGroupAuth gates the experiment routes so that only accounts in the
// configured group (default "exp") may drive experiments. Must run after
// UserAuth, which populates the "user_group" context value.
func ExperimentGroupAuth() gin.HandlerFunc {
	return func(c *gin.Context) {
		required := ExperimentGroup()
		group := c.GetString("user_group")
		if group == "" {
			group = c.GetString("group")
		}
		if group != required {
			c.JSON(http.StatusForbidden, gin.H{
				"success": false,
				"message": "experiment console requires membership of group '" + required + "'",
			})
			c.Abort()
			return
		}
		c.Next()
	}
}
