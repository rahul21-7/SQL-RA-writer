FROM golang:1.25-alpine AS builder

WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download

COPY main.go ./
COPY internal ./internal
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/ra-sql-agent .

FROM alpine:3.21

RUN adduser -D -u 10001 forge
WORKDIR /app

COPY --from=builder /out/ra-sql-agent /app/ra-sql-agent
COPY static /app/static

RUN mkdir -p /app/data && chown -R forge:forge /app
USER forge

EXPOSE 8080
ENV PORT=8080
ENV OPEN_BROWSER=false

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD wget -qO- http://127.0.0.1:8080/healthz || exit 1

ENTRYPOINT ["/app/ra-sql-agent", "web", "--no-browser"]
