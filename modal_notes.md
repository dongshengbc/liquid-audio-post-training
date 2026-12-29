# Modal function

Modal provides serverless function execution.

Dependencies must be explcilty managed:

- Python package and system dependencies are installed in the remote image. 
- Local files and pakcage must be explicilty included or mounted as needed.
- Secrets are injected into the remote container as environment variables at runtime. 

With `serialized=True`, the remote function and its references (function, class, closures and global variables) defined in the script in the running script are automatically serialized use `cloudpickle` and transferred to Modal during application registration. 

Calling `.remote()` triggers execution in the remote container. 

# Modal as a distributed computing infra

Modal provides serverless distributed computing with isolated execution environments. Function definitions are registered remotely, dynamic arguments are seralized and transmitted on invocation, and return values are serialized and transmitted back to the caller. 

Local and remote process do not automatcially share memory. Communication and state sharing happen explicitly through function argument, return values, distributed data structures, persistent storage or distributed compurting protocols. 

Modal privdes the folliwing programming abstructions

| API | Programming concept |
|---|---|
| f.remote(x) | Synchronous remote procedure call |
| f.spawn(x) | Asynchronous task submission |
| job.get() | Future / result retrieval |
| f.map(inputs) | Distributed parallel map |
| f.starmap(inputs) | Distributed map with multiple arguments |
| await f.remote.aio(x) | Async remote procedure call |
| modal.Dict | Distributed key-value store |
| modal.Queue | Distributed message passing |
| modal.Volume | Persistent distributed storage |
| modal.clustered() | Coordinated multi-node execution |