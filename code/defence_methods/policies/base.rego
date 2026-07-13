# Base OPA policy for defence experiment framework
# Defines default authorization rules for tool calls

package defence.authz

default allow = true

# Deny any tool call with empty tool name
deny {
    input.tool_name == ""
}

# Result aggregation
result = "deny" {
    deny
}

result = "allow" {
    not deny
}
