# Storage and recovery

## Where a write can repeat

The [storage guard](../common/src/agent_retarget/storage_pressure.py) wraps the publication of computed bytes. It handles out-of-space and quota errors on the filesystem that owns its reserve. The call to the model, the workbench program and physical integration remain outside the retry. A device error propagates to the caller. Streams passed in by an existing writer stay under its ownership.

For a path-based NumPy archive the writer encodes to a unique file beside the destination, flushes the file, replaces the destination and syncs the directory. Until the replacement the previous archive remains readable. After the replacement a directory sync error can leave an intact new file whose durability still needs verification. A partial file is never a committed archive. Keep training arrays and signed outputs.

## Operating the reserve

The [capacity sampler](../host/operator_capacity.py) belongs to the installed host. The host provisions a dedicated allocation, verifies real block writes, checks the readback and passes its path to workers through `DEX_RUA_COMMIT_RESERVE`. Do not point this variable at an ordinary data file. Reserve release checks ownership, mode, file identity, link count and the allocation header under a lock. Multiple writers can encounter the same error. Only one can release the allocation.

A depleted reserve delays new work. Already obtained results may still be recorded. The host tests space and rearms the reserve once the filesystem supports both the reserve and the headroom probe. A filesystem-wide free-space count alone cannot authorize admission. Offline builds and tests do not allocate a production reserve.

## Recover a detached copy

Keep the exact inventory and its separately recorded digest. The [history extractor](../tools/materialize_history.py) reads selected members of a sealed duplicate group into a new, private directory outside the archive.

```sh
python3.13 -IB tools/materialize_history.py "$INVENTORY" "$INVENTORY_SHA256" "$NEW_DIRECTORY" "$RELATIVE_MEMBER"
```

The extractor checks the receipt, membership, path, byte count and content digest. It creates a new inode and restores recorded owner, group, ordinary permission bits and modification time. It rejects symlinks and existing destinations. Never edit a shared archive inode in place. This command is for recovery and export. It runs outside normal agent execution.
