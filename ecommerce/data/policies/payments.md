# Demonstration checkout and payment policy

## Fictional payment methods

This portfolio store uses fictional saved payment profiles. A demo card contains a display label and a four-digit suffix, never a real card number or CVV. Dummy card checkout records simulated_paid. Cash on delivery records simulated_pending. These statuses do not establish an actual bank payment or charge. The assistant cannot collect payment credentials or execute a financial transaction.

## Saved checkout details and order history

At checkout, the backend verifies that the selected saved address and payment method belong to the chosen customer. It calculates product prices from the catalog and preserves purchase-time address, payment-label, and item snapshots. Later profile edits do not rewrite an existing order. Retrying the same checkout operation with the same payload returns the original purchase rather than creating another order.

## Payment and refund boundaries

No real payment gateway, bank settlement, chargeback, or card validation is integrated. Refund questions must use the separate refund records and refund policy. An absent financial record is not evidence that a payment or refund succeeded. If a customer needs an action outside the supported tools, explain the limitation and arrange human assistance.
