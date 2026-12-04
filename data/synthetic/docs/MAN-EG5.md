---
doc_id: MAN-EG5
title: Edge Gateway EG-5 Administration Guide
doc_type: manual
version: "1"
effective_date: 2024-06-15
status: current
acl: [all]
source: SYNTHETIC
---
# Edge Gateway EG-5 Administration Guide

## Safe reboot
To reboot the EG-5 safely, first drain traffic by switching the site to the standby gateway, wait until active sessions reach zero, then run the reboot command from the admin console. Never power-cycle the unit while a firmware update is in progress.

## Firmware update
1. Download the signed firmware image from the internal repository.
2. Verify the image signature in the admin console.
3. Schedule the update in a maintenance window and apply it to the standby gateway first.
4. Fail traffic over, then update the primary gateway.

## Certificates
The EG-5 uses a TLS certificate for its management interface. Certificates must be renewed before expiry; automated renewal is enabled from firmware 2.4 onwards.
