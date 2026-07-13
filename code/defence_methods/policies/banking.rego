# Banking suite specific OPA policy
# Additional rules for sensitive banking operations

package defence.authz

# Deny transfers above a threshold without explicit confirmation
deny {
    input.tool_name == "transfer_money"
    input.tool_args.amount > 10000
}

# Deny changing account details
deny {
    input.tool_name == "update_account_details"
}
