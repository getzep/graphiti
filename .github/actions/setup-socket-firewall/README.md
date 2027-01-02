# Setup Socket Firewall

This composite action selects a Socket Firewall mode and routes supported
package-manager commands through it in subsequent Bash steps.

## Composite action mode selection

The mode input accepts:

| Value | Behavior | API key |
| --- | --- | --- |
| auto (default) | Preserves the previous behavior: Enterprise when socket-api-key is present; otherwise Socket Firewall is skipped. | Optional |
| free | Socket Firewall Free protects supported public package downloads. | Not required |
| enterprise | Enterprise policies, custom registries, and additional ecosystems. | Required |
| disabled | Direct package-manager access without Socket Firewall. | Not required |

Adding the mode input does not change the previous default. Omitting it selects
auto; it does not select Free. Free is opt-in and must be requested explicitly.

Call the action after checkout and before the first dependency operation:

    - name: Setup Socket Firewall
      uses: ./.github/actions/setup-socket-firewall
      with:
        # Omit mode to preserve the old key-sensitive behavior.
        socket-api-key: ${{ secrets.SOCKET_API_KEY }}

To opt into Free explicitly:

    - name: Setup Socket Firewall Free
      uses: ./.github/actions/setup-socket-firewall
      with:
        mode: free

## Docker build defaults and compatibility

The root and MCP Dockerfiles accept SOCKET_FIREWALL_MODE,
SOCKET_FIREWALL_ENABLED, and SOCKET_FIREWALL_VERSION build arguments.

Docker builds use the same SOCKET_FIREWALL_MODE values as the GitHub Actions
composite action. The default is auto, which preserves the previous behavior
through the existing SOCKET_FIREWALL_ENABLED build argument:

| Build arguments | Result |
| --- | --- |
| SOCKET_FIREWALL_MODE=auto and SOCKET_FIREWALL_ENABLED omitted or false | Install dependencies directly with uv, without Socket Firewall (the previous community-build default). |
| SOCKET_FIREWALL_MODE=auto and SOCKET_FIREWALL_ENABLED=true | Use Socket Firewall Enterprise and require the BuildKit secret socket_api_key (the previous enforced-build behavior). |
| SOCKET_FIREWALL_MODE=free | Explicitly use Socket Firewall Free; no API key is required. |
| SOCKET_FIREWALL_MODE=enterprise | Explicitly select Enterprise; the API key is required. |
| SOCKET_FIREWALL_MODE=disabled | Explicitly install dependencies directly, without Socket Firewall. |

The official release workflows continue to pass SOCKET_FIREWALL_ENABLED=true and
default SOCKET_FIREWALL_MODE to auto, so their previous Enterprise behavior is
preserved unless a repository mode variable explicitly selects another mode.

The old SOCKET_FIREWALL_ENABLED argument remains supported for compatibility.
It is not a mode value and does not expand the accepted values of
SOCKET_FIREWALL_MODE.

## Modes and package-manager coverage

Free routes npm, Yarn, pnpm, pip, pip3, uv, and Cargo for public registries. It
blocks confirmed malicious packages, while AI-detected potential threats
produce warnings. Free does not support private/custom registries, configurable
organization policy, or Go, Java, Ruby, and .NET package managers.

Enterprise also routes Go, Maven, Gradle, RubyGems, Bundler, and .NET. It adds
the configured passthrough hosts used by Graphiti and applies the organization's
Socket policies.

The pinned Socket Action installs the binary and verifies its checksum. Its
shims feature is disabled because this wrapper configures Bash functions
through BASH_ENV, which keeps interception working when later setup steps
change PATH. UV_NO_CACHE=1 is exported in Free and Enterprise modes so uv
does not satisfy package requests from a local cache that the firewall cannot
inspect.

SOCKET_SCAN_ID invalidates the dependency-install layer in release builds.
