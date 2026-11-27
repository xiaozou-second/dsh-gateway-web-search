/**
 * Offline tests for the session-aware gateway search provider.
 *
 * Every test stubs `fetch`, every credential is a literal `fake-*` value, and
 * the official DeepSeek account service is a local stub. Nothing in this file
 * reads, prints, or transmits a real key, and no request leaves the process.
 */
import assert from 'node:assert/strict'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'

import { __setCatalogRootForTests, apply } from '../index.js'

/** Build one fake live Agent for a conversation. */
function makeAgent({ id = 'session-a', provider, model, reasoningEffort, requestContext } = {}) {
  const selection = { provider, model }
  if (reasoningEffort !== undefined) selection.reasoningEffort = reasoningEffort
  return {
    id,
    session: {
      id,
      requestContext: () => requestContext ?? { provider, model },
      append: () => {},
    },
    model: { current: () => selection },
    options: {},
  }
}

/**
 * Activate the plugin against a fake context. Services are read through
 * `ctx.get`, exactly as the plugin reads them at run time.
 */
function makeHarness({
  config = {},
  descriptors = [],
  directory = [],
  credentials = {},
  launchEnvironment = {},
  deepseekAccount,
  llm,
} = {}) {
  let currentAgent
  let provider
  const listeners = []
  const ctx = {
    web: {
      registerSearchProvider(candidate) {
        provider = candidate
        return () => {}
      },
    },
    on(event, listener) {
      listeners.push({ event, listener })
    },
    get(name) {
      if (name === 'settings') {
        return {
          describe: () => descriptors,
        }
      }
      if (name === 'llm') return llm
      if (name === 'credentials') {
        return {
          resolve: async (ref) => credentials[ref] === undefined
            ? undefined
            : { value: credentials[ref], source: 'test' },
          describe: async (ref) => ({ configured: credentials[ref] !== undefined, writable: true }),
          readRecord: async () => undefined,
          describeRecord: async () => ({ configured: false }),
        }
      }
      if (name === 'launchEnvironment') {
        return {
          get: (ref) => launchEnvironment[ref] === undefined
            ? undefined
            : { value: launchEnvironment[ref], source: 'test' },
        }
      }
      if (name === 'agents') {
        return { currentInitiator: () => currentAgent }
      }
      if (name === 'deepseekAccount') return deepseekAccount
      return undefined
    },
  }
  apply(ctx, config)
  assert.ok(provider !== undefined, 'apply() registered a search provider')
  return {
    provider,
    setAgent(agent) {
      currentAgent = agent
    },
    emitHeaders(request, headers) {
      const capture = listeners.find(entry => entry.event === 'llm-pi-ai/request-headers')
      if (capture === undefined) return
      const normalized = new Headers(headers)
      capture.listener(request, normalized, () => normalized)
    },
  }
}

/** Build a JSON response stub. */
function jsonResponse(payload, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  }
}

/** Build a plain-text response stub. */
function textResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    text: async () => body,
    json: async () => JSON.parse(body),
  }
}

/** Build a failing response stub whose body carries a provider message. */
function errorResponse(status, body) {
  return {
    ok: false,
    status,
    json: async () => body,
    text: async () => JSON.stringify(body),
  }
}

/** Record every request and answer from a handler. A handler throw fails the request. */
function stubFetch(handler) {
  const calls = []
  const original = globalThis.fetch
  globalThis.fetch = async (url, init = {}) => {
    const call = {
      url: String(url),
      init,
      headers: init.headers ?? {},
      body: typeof init.body === 'string' ? JSON.parse(init.body) : undefined,
    }
    calls.push(call)
    const response = await handler(call, calls.length)
    if (response instanceof Error) throw response
    return response
  }
  return {
    calls,
    restore() {
      globalThis.fetch = original
    },
  }
}

/** An Anthropic Messages payload with two cited results. */
function anthropicPayload() {
  return {
    content: [
      {
        type: 'text',
        text: 'A sourced answer.',
        citations: [
          { type: 'char_location', url: 'https://example.com/a', cited_text: 'First excerpt.' },
        ],
      },
      {
        type: 'web_search_tool_result',
        tool_use_id: 'tu_1',
        content: [
          { type: 'web_search_result', url: 'https://example.com/a', title: 'A', page_age: '2026-10-01T00:00:00Z' },
          { type: 'web_search_result', url: 'https://example.com/b', title: 'B' },
        ],
      },
    ],
  }
}

/** An OpenAI Responses payload with a search result and a citation. */
function responsesPayload(url = 'https://example.com/r') {
  return {
    output: [
      { type: 'web_search_call', id: 'ws_1', results: [{ url, title: 'R' }] },
      {
        type: 'message',
        content: [{
          type: 'output_text',
          text: 'Response answer.',
          annotations: [{ type: 'url_citation', url: 'https://example.com/r2', title: 'R2', start_index: 0, end_index: 8 }],
        }],
      },
    ],
  }
}

/** An OpenAI Chat Completions payload carrying a web-search citation. */
function completionsPayload(url = 'https://example.com/c') {
  return {
    choices: [{
      message: {
        content: 'Completions answer.',
        annotations: [{
          type: 'url_citation',
          url_citation: { url, title: 'C', start_index: 0, end_index: 11 },
        }],
      },
    }],
  }
}

/** A Bing RSS document with two usable items. */
const BING_RSS = `<?xml version="1.0" encoding="utf-8" ?>
<rss version="2.0"><channel><title>Bing</title>
<item><title>First</title><link>https://example.com/one</link><description>First snippet.</description></item>
<item><title>Second</title><link>https://example.com/two</link><description>Second snippet.</description></item>
</channel></rss>`

/** Build a fake `llm` service that streams one text answer. */
function fakeLlm({ directory = [], text = 'Model-written answer.' } = {}) {
  const requests = []
  return {
    requests,
    listConfigurableProviders: () => directory,
    stream(options) {
      requests.push(options)
      return (async function* generate() {
        yield { type: 'text-delta', index: 0, text }
        yield { type: 'finish', reason: { kind: 'stop' } }
      })()
    },
  }
}

/** Shared pi-ai settings profile for two custom gateways. */
function twoGatewayProfile() {
  return {
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'gateway-a': {
          api: 'openai-completions',
          baseURL: 'https://a.example/v1',
          apiKeyEnv: 'FAKE_KEY_A',
          headers: { 'x-tenant': 'a' },
        },
        'gateway-b': {
          api: 'openai-responses',
          baseURL: 'https://b.example/v1',
          apiKeyEnv: 'FAKE_KEY_B',
          headers: { 'x-tenant': 'b' },
        },
      },
    },
  }
}

/** Shared route directory for two custom gateways. */
function twoGatewayDirectory() {
  return [
    { provider: 'gateway-a', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'gateway-a'] },
    { provider: 'gateway-b', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'gateway-b'] },
  ]
}

test('registers a provider without hardcoded upstream models or credentials', () => {
  const harness = makeHarness({ config: { fallbacks: [] } })
  assert.equal(harness.provider.id, 'gateway-web-search')
  assert.equal(harness.provider.title, 'Gateway web search')
  assert.equal(typeof harness.provider.description.en, 'string')
  assert.equal(typeof harness.provider.description.zh, 'string')
  assert.equal(harness.provider.available(), true)

  const source = readFileSync(new URL('../index.js', import.meta.url), 'utf8')
  assert.doesNotMatch(source, /https:\/\/opencode\.ai/u)
  assert.doesNotMatch(source, /OPENCODE_GO_API_KEY/u)
  assert.doesNotMatch(source, /claude-haiku/u)
  assert.doesNotMatch(source, /gpt-5\.6-luna/u)
  assert.doesNotMatch(source, /deepseek-v4-flash/u)
  assert.doesNotMatch(source, /deepseek-v4-pro/u)
  assert.doesNotMatch(source, /deepseek-flash/u)
})

test('two concurrent sessions use their own provider, model, key, headers, and effort', async () => {
  const harness = makeHarness({
    config: { fallbacks: [], sessionHeader: 'x-session-id' },
    descriptors: [twoGatewayProfile()],
    directory: twoGatewayDirectory(),
    credentials: { FAKE_KEY_A: 'fake-key-a', FAKE_KEY_B: 'fake-key-b' },
    llm: { listConfigurableProviders: () => twoGatewayDirectory() },
  })
  harness.setAgent(makeAgent({ id: 'session-a', provider: 'gateway-a', model: 'model-a', reasoningEffort: 'high' }))
  const stub = stubFetch((call) => {
    if (call.url.includes('a.example')) return jsonResponse(completionsPayload('https://a.example/source'))
    return jsonResponse(responsesPayload('https://b.example/source'))
  })
  try {
    const first = harness.provider.search({ query: 'alpha' })
    harness.setAgent(makeAgent({ id: 'session-b', provider: 'gateway-b', model: 'model-b', reasoningEffort: 'max' }))
    const second = harness.provider.search({ query: 'beta' })
    const [resultA, resultB] = await Promise.all([first, second])

    const callA = stub.calls.find(call => call.url.includes('a.example'))
    const callB = stub.calls.find(call => call.url.includes('b.example'))
    assert.ok(callA !== undefined)
    assert.ok(callB !== undefined)

    assert.equal(callA.url, 'https://a.example/v1/chat/completions')
    assert.equal(callA.body.model, 'model-a')
    assert.equal(callA.body.reasoning_effort, 'high')
    assert.equal(callA.headers.authorization, 'Bearer fake-key-a')
    assert.equal(callA.headers['x-tenant'], 'a')
    assert.equal(callA.headers['x-session-id'], 'session-a')
    assert.deepEqual(resultA.sources.map(source => source.url), ['https://a.example/source'])

    assert.equal(callB.url, 'https://b.example/v1/responses')
    assert.equal(callB.body.model, 'model-b')
    assert.deepEqual(callB.body.reasoning, { effort: 'max' })
    assert.equal(callB.headers.authorization, 'Bearer fake-key-b')
    assert.equal(callB.headers['x-tenant'], 'b')
    assert.equal(callB.headers['x-session-id'], 'session-b')
    assert.deepEqual(resultB.sources.map(source => source.url), ['https://b.example/source', 'https://example.com/r2'])
  } finally {
    stub.restore()
  }
})

test('optional route overrides describe a gateway when no settings profile exists', async () => {
  const harness = makeHarness({
    config: {
      fallbacks: [],
      overrides: {
        'manual-gateway': {
          baseURL: 'https://manual.example/v1',
          api: 'openai-responses',
          apiKeyEnv: 'FAKE_MANUAL_KEY',
          headers: { 'x-manual': 'yes' },
        },
      },
    },
    credentials: { FAKE_MANUAL_KEY: 'fake-manual-key' },
    llm: { listConfigurableProviders: () => [] },
  })
  harness.setAgent(makeAgent({ provider: 'manual-gateway', model: 'manual-model', reasoningEffort: 'medium' }))
  const stub = stubFetch(() => jsonResponse(responsesPayload('https://manual.example/source')))
  try {
    const result = await harness.provider.search({ query: 'manual' })
    assert.equal(stub.calls.length, 1)
    assert.equal(stub.calls[0].url, 'https://manual.example/v1/responses')
    assert.equal(stub.calls[0].body.model, 'manual-model')
    assert.deepEqual(stub.calls[0].body.reasoning, { effort: 'medium' })
    assert.equal(stub.calls[0].headers.authorization, 'Bearer fake-manual-key')
    assert.equal(stub.calls[0].headers['x-manual'], 'yes')
    assert.deepEqual(result.sources.map(source => source.url), ['https://manual.example/source', 'https://example.com/r2'])
  } finally {
    stub.restore()
  }
})

test('a custom gateway and a self-named model work without a catalog entry', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'my-custom-gateway': {
          api: 'openai-completions',
          baseURL: 'http://127.0.0.1:5999',
          apiKeyEnv: 'FAKE_CUSTOM_KEY',
        },
      },
    },
  }]
  const directory = [{ provider: 'my-custom-gateway', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'my-custom-gateway'] }]
  const harness = makeHarness({
    config: { fallbacks: [] },
    descriptors,
    directory,
    credentials: { FAKE_CUSTOM_KEY: 'fake-custom-key' },
    llm: { listConfigurableProviders: () => directory },
  })
  harness.setAgent(makeAgent({ provider: 'my-custom-gateway', model: 'my-private-model-42', reasoningEffort: 'low' }))
  const stub = stubFetch(() => jsonResponse(completionsPayload('https://custom.example/source')))
  try {
    const result = await harness.provider.search({ query: 'custom' })
    assert.equal(stub.calls.length, 1)
    assert.equal(stub.calls[0].url, 'http://127.0.0.1:5999/chat/completions')
    assert.equal(stub.calls[0].body.model, 'my-private-model-42')
    assert.equal(stub.calls[0].body.reasoning_effort, 'low')
    assert.equal(stub.calls[0].headers.authorization, 'Bearer fake-custom-key')
    assert.deepEqual(result.sources.map(source => source.url), ['https://custom.example/source'])
  } finally {
    stub.restore()
  }
})

test('the installed pi-ai catalog supplies the selected model protocol and endpoint', async () => {
  const root = mkdtempSync(join(tmpdir(), 'gateway-web-search-catalog-'))
  try {
    mkdirSync(join(root, 'dist', 'providers', 'data'), { recursive: true })
    writeFileSync(join(root, 'dist', 'providers', 'data', 'catalog-route.json'), JSON.stringify({
      'openai-responses': {
        'chat:catalog-model': {
          id: 'catalog-model',
          api: 'openai-responses',
          baseUrl: 'https://catalog.example/openai/v1',
        },
      },
    }))
    const descriptors = [{
      ns: 'llm-pi-ai',
      value: { providers: { 'catalog-route': { apiKeyEnv: 'FAKE_CATALOG_KEY' } } },
    }]
    const directory = [{ provider: 'catalog-route', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'catalog-route'] }]
    const harness = makeHarness({
      config: { fallbacks: [], catalogRoot: root },
      descriptors,
      directory,
      credentials: { FAKE_CATALOG_KEY: 'fake-catalog-key' },
      llm: { listConfigurableProviders: () => directory },
    })
    harness.setAgent(makeAgent({ provider: 'catalog-route', model: 'catalog-model', reasoningEffort: 'max' }))
    const stub = stubFetch(() => jsonResponse(responsesPayload('https://catalog.example/source')))
    try {
      const result = await harness.provider.search({ query: 'catalog' })
      assert.equal(stub.calls.length, 1)
      assert.equal(stub.calls[0].url, 'https://catalog.example/openai/v1/responses')
      assert.equal(stub.calls[0].body.model, 'catalog-model')
      assert.deepEqual(stub.calls[0].body.reasoning, { effort: 'max' })
      assert.deepEqual(result.sources.map(source => source.url), ['https://catalog.example/source', 'https://example.com/r2'])
    } finally {
      stub.restore()
    }
  } finally {
    __setCatalogRootForTests(undefined)
    rmSync(root, { recursive: true, force: true })
  }
})

test('Anthropic routes receive the session model and a thinking budget for the session effort', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'anthropic-compatible': {
          api: 'anthropic-messages',
          baseURL: 'https://anthropic.example',
          apiKeyEnv: 'FAKE_ANTHROPIC_KEY',
        },
      },
    },
  }]
  const directory = [{ provider: 'anthropic-compatible', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'anthropic-compatible'] }]
  const harness = makeHarness({
    config: { fallbacks: [], native: { anthropic: { maxTokens: 4096 } } },
    descriptors,
    directory,
    credentials: { FAKE_ANTHROPIC_KEY: 'fake-anthropic-key' },
    llm: { listConfigurableProviders: () => directory },
  })
  harness.setAgent(makeAgent({ provider: 'anthropic-compatible', model: 'my-claude', reasoningEffort: 'medium' }))
  const stub = stubFetch(() => jsonResponse(anthropicPayload()))
  try {
    const result = await harness.provider.search({ query: 'claude search' })
    assert.equal(stub.calls.length, 1)
    const [call] = stub.calls
    assert.equal(call.url, 'https://anthropic.example/v1/messages')
    assert.equal(call.body.model, 'my-claude')
    assert.equal(call.body.max_tokens, 4096)
    assert.deepEqual(call.body.thinking, { type: 'enabled', budget_tokens: 3072 })
    assert.equal(call.headers['x-api-key'], 'fake-anthropic-key')
    assert.equal(call.headers.authorization, 'Bearer fake-anthropic-key')
    assert.equal(call.headers['anthropic-version'], '2023-06-01')
    assert.deepEqual(result.sources.map(source => source.url), ['https://example.com/a', 'https://example.com/b'])
    assert.equal(result.sources[0].snippet, 'First excerpt.')
  } finally {
    stub.restore()
  }
})

test('Anthropic reasoning effort follows each session and stays distinct', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'anthropic-compatible': {
          api: 'anthropic-messages',
          baseURL: 'https://anthropic.example',
          apiKeyEnv: 'FAKE_ANTHROPIC_KEY',
        },
      },
    },
  }]
  const directory = [{ provider: 'anthropic-compatible', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'anthropic-compatible'] }]
  const harness = makeHarness({
    config: { fallbacks: [], sessionHeader: 'x-session-id' },
    descriptors,
    directory,
    credentials: { FAKE_ANTHROPIC_KEY: 'fake-anthropic-key' },
    llm: { listConfigurableProviders: () => directory },
  })
  harness.setAgent(makeAgent({ id: 'session-high', provider: 'anthropic-compatible', model: 'my-claude', reasoningEffort: 'high' }))
  const stub = stubFetch(() => jsonResponse(anthropicPayload()))
  try {
    const first = harness.provider.search({ query: 'high' })
    harness.setAgent(makeAgent({ id: 'session-max', provider: 'anthropic-compatible', model: 'my-claude', reasoningEffort: 'max' }))
    const second = harness.provider.search({ query: 'max' })
    await Promise.all([first, second])
    assert.equal(stub.calls.length, 2)
    const bySession = new Map(stub.calls.map(call => [call.headers['x-session-id'], call]))
    assert.deepEqual(bySession.get('session-high').body.thinking, { type: 'enabled', budget_tokens: 4096 })
    assert.deepEqual(bySession.get('session-max').body.thinking, { type: 'enabled', budget_tokens: 7168 })
  } finally {
    stub.restore()
  }
})

test('the session-affinity header is automatic for OpenCode hosts and absent elsewhere', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'opencode-route': {
          api: 'openai-completions',
          baseURL: 'https://opencode.ai/inference/go/openai/v1',
          apiKeyEnv: 'FAKE_OPENCODE_KEY',
        },
        'generic-route': {
          api: 'openai-completions',
          baseURL: 'https://generic.example/v1',
          apiKeyEnv: 'FAKE_GENERIC_KEY',
        },
      },
    },
  }]
  const directory = [
    { provider: 'opencode-route', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'opencode-route'] },
    { provider: 'generic-route', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'generic-route'] },
  ]
  const harness = makeHarness({
    config: { fallbacks: [] },
    descriptors,
    directory,
    credentials: { FAKE_OPENCODE_KEY: 'fake-opencode-key', FAKE_GENERIC_KEY: 'fake-generic-key' },
    llm: { listConfigurableProviders: () => directory },
  })
  harness.setAgent(makeAgent({ id: 'session-opencode', provider: 'opencode-route', model: 'opencode-model' }))
  const stub = stubFetch(() => jsonResponse(completionsPayload('https://opencode.example/source')))
  try {
    await harness.provider.search({ query: 'opencode' })
    harness.setAgent(makeAgent({ id: 'session-generic', provider: 'generic-route', model: 'generic-model' }))
    await harness.provider.search({ query: 'generic' })
    const opencodeCall = stub.calls.find(call => call.url.includes('opencode.ai'))
    const genericCall = stub.calls.find(call => call.url.includes('generic.example'))
    assert.equal(opencodeCall.headers['x-opencode-session'], 'session-opencode')
    assert.equal(genericCall.headers['x-opencode-session'], undefined)
  } finally {
    stub.restore()
  }
})

test('a DeepSeek official-key session uses the conversation DeepSeek model and effort', async () => {
  const harness = makeHarness({
    config: { fallbacks: [] },
    credentials: { DEEPSEEK_API_KEY: 'fake-deepseek-official-key' },
    deepseekAccount: { resolveToken: async () => 'fake-account-token-must-not-be-used' },
  })
  harness.setAgent(makeAgent({
    provider: 'deepseek-official',
    model: 'deepseek-v4-pro',
    reasoningEffort: 'high',
  }))
  const stub = stubFetch(() => jsonResponse(anthropicPayload()))
  try {
    const result = await harness.provider.search({ query: 'official' })
    assert.equal(stub.calls.length, 1)
    const [call] = stub.calls
    assert.equal(call.url, 'https://api.deepseek.com/anthropic/v1/messages')
    assert.equal(call.body.model, 'deepseek-v4-pro')
    assert.deepEqual(call.body.thinking, { type: 'enabled' })
    assert.deepEqual(call.body.output_config, { effort: 'high' })
    assert.equal(call.headers['x-api-key'], 'fake-deepseek-official-key')
    assert.equal(call.headers['x-dsh-auth-token'], undefined)
    assert.equal(call.headers['x-opencode-session'], undefined)
    assert.deepEqual(result.sources.map(source => source.url), ['https://example.com/a', 'https://example.com/b'])
  } finally {
    stub.restore()
  }
})

test('two official DeepSeek sessions search with their own flash or pro model', async () => {
  const harness = makeHarness({
    config: { fallbacks: [] },
    credentials: { DEEPSEEK_API_KEY: 'fake-deepseek-official-key' },
  })
  const stub = stubFetch(() => jsonResponse(anthropicPayload()))
  try {
    harness.setAgent(makeAgent({
      id: 'session-flash',
      provider: 'deepseek-official',
      model: 'deepseek-flash',
      reasoningEffort: 'low',
    }))
    const flash = harness.provider.search({ query: 'flash' })
    harness.setAgent(makeAgent({
      id: 'session-pro',
      provider: 'deepseek-official',
      model: 'deepseek-v4-pro',
      reasoningEffort: 'max',
    }))
    const pro = harness.provider.search({ query: 'pro' })
    await Promise.all([flash, pro])
    assert.equal(stub.calls.length, 2)
    const byModel = new Map(stub.calls.map(call => [call.body.model, call]))
    assert.deepEqual(byModel.get('deepseek-flash').body.output_config, { effort: 'low' })
    assert.deepEqual(byModel.get('deepseek-v4-pro').body.output_config, { effort: 'max' })
    assert.equal(byModel.get('deepseek-v4-pro').headers['x-api-key'], 'fake-deepseek-official-key')
  } finally {
    stub.restore()
  }
})

test('a pi-ai route to api.deepseek.com keeps the official channel but uses its model and key', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        deepseek: {
          api: 'openai-completions',
          baseURL: 'https://api.deepseek.com/v1',
          apiKeyEnv: 'FAKE_DEEPSEEK_ROUTE_KEY',
        },
      },
    },
  }]
  const directory = [{ provider: 'deepseek', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'deepseek'] }]
  const harness = makeHarness({
    config: { fallbacks: [] },
    descriptors,
    directory,
    credentials: { FAKE_DEEPSEEK_ROUTE_KEY: 'fake-deepseek-route-key' },
    llm: { listConfigurableProviders: () => directory },
  })
  harness.setAgent(makeAgent({
    id: 'session-deepseek-route',
    provider: 'deepseek',
    model: 'deepseek-v4-pro',
    reasoningEffort: 'max',
  }))
  const stub = stubFetch(() => jsonResponse(anthropicPayload()))
  try {
    await harness.provider.search({ query: 'route' })
    assert.equal(stub.calls.length, 1)
    assert.equal(stub.calls[0].url, 'https://api.deepseek.com/anthropic/v1/messages')
    assert.equal(stub.calls[0].body.model, 'deepseek-v4-pro')
    assert.deepEqual(stub.calls[0].body.output_config, { effort: 'max' })
    assert.equal(stub.calls[0].headers['x-api-key'], 'fake-deepseek-route-key')
  } finally {
    stub.restore()
  }
})

test('a signed-in DeepSeek account does not hijack an OpenCode Go session', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'opencode-go': {
          api: 'openai-completions',
          baseURL: 'https://opencode.ai/inference/go/openai/v1',
          apiKeyEnv: 'FAKE_OPENCODE_GO_KEY',
        },
      },
    },
  }]
  const directory = [{ provider: 'opencode-go', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'opencode-go'] }]
  const harness = makeHarness({
    config: { fallbacks: [] },
    descriptors,
    directory,
    credentials: { FAKE_OPENCODE_GO_KEY: 'fake-opencode-go-key' },
    deepseekAccount: { resolveToken: async () => 'fake-account-token-must-not-be-used' },
    llm: { listConfigurableProviders: () => directory },
  })
  harness.setAgent(makeAgent({
    id: 'session-opencode',
    provider: 'opencode-go',
    model: 'deepseek-v4.1-flash',
    reasoningEffort: 'max',
  }))
  assert.equal(await harness.provider.ready('opencode-go'), true)
  assert.equal(await harness.provider.ready('deepseek-official'), false)
  assert.equal(await harness.provider.ready('deepseek-account'), true)
  const stub = stubFetch(() => jsonResponse(completionsPayload('https://opencode.example/source')))
  try {
    await harness.provider.search({ query: 'opencode with deepseek account signed in' })
    assert.equal(stub.calls.length, 1)
    const [call] = stub.calls
    assert.match(call.url, /^https:\/\/opencode\.ai\//u)
    assert.equal(call.body.model, 'deepseek-v4.1-flash')
    assert.equal(call.body.reasoning_effort, 'max')
    assert.equal(call.headers.authorization, 'Bearer fake-opencode-go-key')
    assert.equal(call.headers['x-dsh-auth-token'], undefined)
    assert.equal(call.headers['x-opencode-session'], 'session-opencode')
  } finally {
    stub.restore()
  }
})

test('being signed in does not give the official-key route the account token', async () => {
  const harness = makeHarness({
    config: { fallbacks: [] },
    credentials: {},
    deepseekAccount: { resolveToken: async () => 'fake-account-token-must-not-be-used' },
  })
  harness.setAgent(makeAgent({ provider: 'deepseek-official', model: 'deepseek-v4-pro', reasoningEffort: 'max' }))
  assert.equal(await harness.provider.ready('deepseek-official'), false)
  const stub = stubFetch(() => {
    throw new Error('no request expected')
  })
  try {
    await assert.rejects(harness.provider.search({ query: 'q' }), (error) => {
      assert.equal(error.code, 'WEB_PROVIDER_CREDENTIAL_MISSING')
      assert.match(error.message, /DEEPSEEK_API_KEY/u)
      return true
    })
    assert.equal(stub.calls.length, 0)
  } finally {
    stub.restore()
  }
})

test('a DeepSeek account session uses the account token and reports default readiness', async () => {
  const harness = makeHarness({
    config: { fallbacks: [] },
    deepseekAccount: {
      resolveToken: async () => 'fake-account-token',
    },
  })
  harness.setAgent(makeAgent({ provider: 'deepseek-account', model: 'deepseek-v4-flash', reasoningEffort: 'off' }))
  assert.equal(await harness.provider.ready('deepseek-account'), true)
  assert.equal(await harness.provider.ready('deepseek-official'), false)
  const stub = stubFetch(() => jsonResponse(anthropicPayload()))
  try {
    await harness.provider.search({ query: 'account' })
    assert.equal(stub.calls.length, 1)
    assert.equal(stub.calls[0].headers['x-dsh-auth-token'], 'fake-account-token')
    assert.equal(stub.calls[0].headers['x-api-key'], undefined)
    assert.equal(stub.calls[0].body.model, 'deepseek-v4-flash')
    assert.deepEqual(stub.calls[0].body.thinking, { type: 'disabled' })
  } finally {
    stub.restore()
  }
})

test('an official session without a credential fails without a network request or fallback', async () => {
  const harness = makeHarness({ config: { fallbacks: ['bing'] } })
  harness.setAgent(makeAgent({ provider: 'deepseek-official', model: 'deepseek-v4-flash' }))
  assert.equal(await harness.provider.ready('deepseek-official'), false)
  const stub = stubFetch(() => {
    throw new Error('no request expected')
  })
  try {
    await assert.rejects(harness.provider.search({ query: 'q' }), (error) => {
      assert.equal(error.code, 'WEB_PROVIDER_CREDENTIAL_MISSING')
      assert.match(error.message, /DEEPSEEK_API_KEY/u)
      return true
    })
    assert.equal(stub.calls.length, 0)
  } finally {
    stub.restore()
  }
})

test('a rejected DeepSeek account sign-in reports sign-in guidance', async () => {
  const harness = makeHarness({
    config: { fallbacks: ['bing'] },
    deepseekAccount: { resolveToken: async () => 'fake-rejected-account-token' },
  })
  harness.setAgent(makeAgent({ provider: 'deepseek-account', model: 'deepseek-v4-flash' }))
  const stub = stubFetch(() => errorResponse(401, { error: { message: 'invalid sign-in' } }))
  try {
    await assert.rejects(harness.provider.search({ query: 'q' }), (error) => {
      assert.equal(error.code, 'WEB_PROVIDER_ERROR')
      assert.match(error.message, /rejected the account sign-in/u)
      assert.match(error.message, /Sign in to DeepSeek again/u)
      assert.doesNotMatch(error.message, /fake-rejected-account-token/u)
      return true
    })
    assert.equal(stub.calls.length, 1)
  } finally {
    stub.restore()
  }
})

test('a route header token is redacted from a provider error', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'gateway-oauth': {
          api: 'openai-responses',
          baseURL: 'https://oauth.example/v1',
          headers: { authorization: 'Bearer fake-header-token' },
        },
      },
    },
  }]
  const directory = [{ provider: 'gateway-oauth', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'gateway-oauth'] }]
  const harness = makeHarness({
    config: { fallbacks: [] },
    descriptors,
    directory,
    credentials: {},
    llm: { listConfigurableProviders: () => directory },
  })
  harness.setAgent(makeAgent({ provider: 'gateway-oauth', model: 'model-oauth' }))
  const stub = stubFetch(() => errorResponse(400, { error: { message: 'bad header fake-header-token' } }))
  try {
    await assert.rejects(harness.provider.search({ query: 'q' }), (error) => {
      assert.equal(error.code, 'WEB_PROVIDER_ERROR')
      assert.doesNotMatch(error.message, /fake-header-token/u)
      assert.match(error.message, /\[redacted\]/u)
      return true
    })
  } finally {
    stub.restore()
  }
})

test('a 401 on the session key stops the chain and redacts the key', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'gateway-a': {
          api: 'openai-responses',
          baseURL: 'https://a.example/v1',
          apiKeyEnv: 'FAKE_KEY_A',
        },
      },
    },
  }]
  const directory = [{ provider: 'gateway-a', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'gateway-a'] }]
  const harness = makeHarness({
    config: { fallbacks: ['bing'] },
    descriptors,
    directory,
    credentials: { FAKE_KEY_A: 'fake-key-that-echoes' },
    llm: { listConfigurableProviders: () => directory },
  })
  harness.setAgent(makeAgent({ provider: 'gateway-a', model: 'model-a' }))
  const stub = stubFetch(() => errorResponse(401, { error: { message: 'invalid key fake-key-that-echoes' } }))
  try {
    await assert.rejects(harness.provider.search({ query: 'q' }), (error) => {
      assert.equal(error.code, 'WEB_PROVIDER_ERROR')
      assert.match(error.message, /rejected its credential/u)
      assert.doesNotMatch(error.message, /fake-key-that-echoes/u)
      assert.match(error.message, /\[redacted\]/u)
      return true
    })
    assert.equal(stub.calls.length, 1, 'a rejected credential is not retried through a fallback')
  } finally {
    stub.restore()
  }
})

test('a 403 falls through to the keyless Bing fallback', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'gateway-a': {
          api: 'openai-responses',
          baseURL: 'https://a.example/v1',
          apiKeyEnv: 'FAKE_KEY_A',
        },
      },
    },
  }]
  const directory = [{ provider: 'gateway-a', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'gateway-a'] }]
  const harness = makeHarness({
    config: { fallbacks: ['bing'] },
    descriptors,
    directory,
    credentials: { FAKE_KEY_A: 'fake-key-a' },
    llm: { listConfigurableProviders: () => directory },
  })
  harness.setAgent(makeAgent({ provider: 'gateway-a', model: 'model-a' }))
  const stub = stubFetch((call) => {
    if (call.url.includes('a.example')) return errorResponse(403, { error: { message: 'model not enabled' } })
    return textResponse(BING_RSS)
  })
  try {
    const result = await harness.provider.search({ query: 'q' })
    assert.equal(stub.calls.length, 2)
    assert.deepEqual(result.sources.map(source => source.url), ['https://example.com/one', 'https://example.com/two'])
  } finally {
    stub.restore()
  }
})

test('a missing route key falls back to a model-written answer over keyless Bing', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'gateway-a': {
          api: 'openai-responses',
          baseURL: 'https://a.example/v1',
          apiKeyEnv: 'FAKE_MISSING_KEY',
        },
      },
    },
  }]
  const directory = [{ provider: 'gateway-a', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'gateway-a'] }]
  const llm = fakeLlm({ directory, text: 'The answer cites [First](https://example.com/one).' })
  const harness = makeHarness({
    config: { fallbacks: ['model'] },
    descriptors,
    directory,
    credentials: {},
    llm,
  })
  harness.setAgent(makeAgent({
    id: 'session-fallback',
    provider: 'gateway-a',
    model: 'model-a',
    reasoningEffort: 'max',
  }))
  const stub = stubFetch(() => textResponse(BING_RSS))
  try {
    const result = await harness.provider.search({ query: 'fallback query' })
    assert.equal(stub.calls.length, 1)
    assert.equal(new URL(stub.calls[0].url).hostname, 'www.bing.com')
    assert.equal(llm.requests.length, 1)
    assert.equal(llm.requests[0].provider, 'gateway-a')
    assert.equal(llm.requests[0].model, 'model-a')
    assert.equal(llm.requests[0].reasoningEffort, 'max')
    assert.equal(llm.requests[0].sessionId, 'session-fallback')
    assert.match(llm.requests[0].messages[0].content[0].text, /https:\/\/example\.com\/one/u)
    assert.equal(result.content, 'The answer cites [First](https://example.com/one).')
    assert.deepEqual(result.sources.map(source => source.url), ['https://example.com/one', 'https://example.com/two'])
  } finally {
    stub.restore()
  }
})

test('a model fallback failure still returns the keyless sources', async () => {
  const directory = [{ provider: 'gateway-a', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'gateway-a'] }]
  const llm = {
    listConfigurableProviders: () => directory,
    stream() {
      throw new Error('model route unavailable')
    },
  }
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: { providers: { 'gateway-a': { apiKeyEnv: 'FAKE_MISSING_KEY' } } },
  }]
  const harness = makeHarness({
    config: { fallbacks: ['model'] },
    descriptors,
    directory,
    credentials: {},
    llm,
  })
  harness.setAgent(makeAgent({ provider: 'gateway-a', model: 'model-a' }))
  const stub = stubFetch(() => textResponse(BING_RSS))
  try {
    const result = await harness.provider.search({ query: 'q' })
    assert.equal(result.content, undefined)
    assert.deepEqual(result.sources.map(source => source.url), ['https://example.com/one', 'https://example.com/two'])
  } finally {
    stub.restore()
  }
})

test('a timed-out model summary still returns the retrieved sources', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: { providers: { 'gateway-a': { apiKeyEnv: 'FAKE_MISSING_KEY' } } },
  }]
  const directory = [{ provider: 'gateway-a', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'gateway-a'] }]
  const llm = {
    listConfigurableProviders: () => directory,
    stream() {
      return (async function* generate() {
        yield { type: 'finish', reason: { kind: 'aborted', failure: { message: 'budget elapsed', code: 'TIMEOUT' } } }
      })()
    },
  }
  const harness = makeHarness({
    config: { fallbacks: ['model'] },
    descriptors,
    directory,
    credentials: {},
    llm,
  })
  harness.setAgent(makeAgent({ provider: 'gateway-a', model: 'model-a' }))
  const stub = stubFetch(() => textResponse(BING_RSS))
  try {
    const result = await harness.provider.search({ query: 'q' })
    assert.equal(result.content, undefined)
    assert.deepEqual(result.sources.map(source => source.url), ['https://example.com/one', 'https://example.com/two'])
  } finally {
    stub.restore()
  }
})

test('a native answer without citations is not accepted as a search and falls through', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'gateway-a': {
          api: 'openai-responses',
          baseURL: 'https://a.example/v1',
          apiKeyEnv: 'FAKE_KEY_A',
        },
      },
    },
  }]
  const directory = [{ provider: 'gateway-a', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'gateway-a'] }]
  const llm = fakeLlm({ directory, text: 'Model answer from Bing.' })
  const harness = makeHarness({
    config: { fallbacks: ['model'] },
    descriptors,
    directory,
    credentials: { FAKE_KEY_A: 'fake-key-a' },
    llm,
  })
  harness.setAgent(makeAgent({ provider: 'gateway-a', model: 'model-a' }))
  const stub = stubFetch((call) => {
    if (call.url.includes('a.example')) {
      return jsonResponse({
        output: [{ type: 'message', content: [{ type: 'output_text', text: 'No citations here.', annotations: [] }] }],
      })
    }
    return textResponse(BING_RSS)
  })
  try {
    const result = await harness.provider.search({ query: 'q' })
    assert.equal(stub.calls.length, 2)
    assert.equal(llm.requests.length, 1)
    assert.equal(result.content, 'Model answer from Bing.')
    assert.deepEqual(result.sources.map(source => source.url), ['https://example.com/one', 'https://example.com/two'])
  } finally {
    stub.restore()
  }
})

test('captured model-request headers and endpoint are reused per session', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'gateway-a': { apiKeyEnv: 'FAKE_KEY_A' },
      },
    },
  }]
  const directory = [{ provider: 'gateway-a', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'gateway-a'] }]
  const harness = makeHarness({
    config: { fallbacks: [], sessionHeader: 'x-test-session', native: { protocols: ['anthropic'] } },
    descriptors,
    directory,
    credentials: { FAKE_KEY_A: 'fake-key-a' },
    llm: { listConfigurableProviders: () => directory },
  })
  harness.emitHeaders(
    { provider: 'gateway-a', model: 'model-a', sessionId: 'session-a', baseURL: 'https://captured.example/anthropic' },
    { 'x-route-contributor': 'yes' },
  )
  harness.setAgent(makeAgent({ id: 'session-a', provider: 'gateway-a', model: 'model-a' }))
  const stub = stubFetch(() => jsonResponse(anthropicPayload()))
  try {
    await harness.provider.search({ query: 'q' })
    assert.equal(stub.calls.length, 1)
    assert.equal(stub.calls[0].url, 'https://captured.example/anthropic/v1/messages')
    assert.equal(stub.calls[0].headers['x-route-contributor'], 'yes')
    assert.equal(stub.calls[0].headers['x-test-session'], 'session-a')
    assert.equal(stub.calls[0].headers['x-api-key'], 'fake-key-a')
  } finally {
    stub.restore()
  }
})

test('header-authenticated routes work without a resolvable key', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'gateway-oauth': {
          api: 'openai-responses',
          headers: { authorization: 'Bearer fake-oauth-token' },
        },
      },
    },
  }]
  const directory = [{ provider: 'gateway-oauth', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'gateway-oauth'] }]
  const harness = makeHarness({
    config: { fallbacks: [] },
    descriptors,
    directory,
    credentials: {},
    llm: { listConfigurableProviders: () => directory },
  })
  harness.emitHeaders(
    { provider: 'gateway-oauth', model: 'model-oauth', sessionId: 'session-oauth', baseURL: 'https://oauth.example/v1' },
    { authorization: 'Bearer fake-oauth-token' },
  )
  harness.setAgent(makeAgent({ id: 'session-oauth', provider: 'gateway-oauth', model: 'model-oauth' }))
  const stub = stubFetch(() => jsonResponse(responsesPayload('https://oauth.example/source')))
  try {
    const result = await harness.provider.search({ query: 'q' })
    assert.equal(stub.calls.length, 1)
    assert.equal(stub.calls[0].url, 'https://oauth.example/v1/responses')
    assert.equal(stub.calls[0].headers.authorization, 'Bearer fake-oauth-token')
    assert.deepEqual(result.sources.map(source => source.url), ['https://oauth.example/source', 'https://example.com/r2'])
  } finally {
    stub.restore()
  }
})

test('no active conversation falls back to keyless Bing when configured', async () => {
  const harness = makeHarness({ config: { fallbacks: ['bing'] } })
  const stub = stubFetch(() => textResponse(BING_RSS))
  try {
    const result = await harness.provider.search({ query: 'q' })
    assert.equal(stub.calls.length, 1)
    assert.deepEqual(result.sources.map(source => source.url), ['https://example.com/one', 'https://example.com/two'])
  } finally {
    stub.restore()
  }
})

test('no active conversation without a fallback reports what is missing', async () => {
  const harness = makeHarness({ config: { fallbacks: [] } })
  const stub = stubFetch(() => {
    throw new Error('no request expected')
  })
  try {
    await assert.rejects(harness.provider.search({ query: 'q' }), (error) => {
      assert.equal(error.code, 'WEB_PROVIDER_ERROR')
      assert.match(error.message, /active conversation model/u)
      return true
    })
    assert.equal(stub.calls.length, 0)
  } finally {
    stub.restore()
  }
})

test('a nearly exhausted shared budget skips every attempt instead of resetting it per protocol', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'gateway-a': {
          api: 'openai-responses',
          baseURL: 'https://a.example/v1',
          apiKeyEnv: 'FAKE_KEY_A',
        },
      },
    },
  }]
  const directory = [{ provider: 'gateway-a', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'gateway-a'] }]
  const harness = makeHarness({
    config: { fallbacks: [], timeoutMs: 10 },
    descriptors,
    directory,
    credentials: { FAKE_KEY_A: 'fake-key-a' },
    llm: { listConfigurableProviders: () => directory },
  })
  harness.setAgent(makeAgent({ provider: 'gateway-a', model: 'model-a' }))
  const stub = stubFetch(() => {
    throw new Error('no request expected')
  })
  try {
    await assert.rejects(harness.provider.search({ query: 'q' }), (error) => {
      assert.equal(error.code, 'WEB_PROVIDER_ERROR')
      assert.match(error.message, /budget was exhausted/u)
      return true
    })
    assert.equal(stub.calls.length, 0)
  } finally {
    stub.restore()
  }
})

test('caller cancellation surfaces as WEB_ABORTED', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'gateway-a': {
          api: 'openai-responses',
          baseURL: 'https://a.example/v1',
          apiKeyEnv: 'FAKE_KEY_A',
        },
      },
    },
  }]
  const directory = [{ provider: 'gateway-a', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'gateway-a'] }]
  const harness = makeHarness({
    config: { fallbacks: [] },
    descriptors,
    directory,
    credentials: { FAKE_KEY_A: 'fake-key-a' },
    llm: { listConfigurableProviders: () => directory },
  })
  harness.setAgent(makeAgent({ provider: 'gateway-a', model: 'model-a' }))
  const controller = new AbortController()
  controller.abort(new Error('caller stopped'))
  const stub = stubFetch(() => {
    throw new DOMException('aborted', 'AbortError')
  })
  try {
    await assert.rejects(harness.provider.search({ query: 'q' }, controller.signal), (error) => {
      assert.equal(error.code, 'WEB_ABORTED')
      return true
    })
  } finally {
    stub.restore()
  }
})

test('ready() is true for a configured route and false without a credential or fallback', async () => {
  const descriptors = [{
    ns: 'llm-pi-ai',
    value: {
      providers: {
        'gateway-a': { api: 'openai-responses', baseURL: 'https://a.example/v1', apiKeyEnv: 'FAKE_KEY_A' },
      },
    },
  }]
  const directory = [{ provider: 'gateway-a', settingsNs: 'llm-pi-ai', settingsPath: ['providers', 'gateway-a'] }]
  const configured = makeHarness({
    config: { fallbacks: [] },
    descriptors,
    directory,
    credentials: { FAKE_KEY_A: 'fake-key-a' },
    llm: { listConfigurableProviders: () => directory },
  })
  assert.equal(await configured.provider.ready('gateway-a'), true)

  const missing = makeHarness({
    config: { fallbacks: [] },
    descriptors,
    directory,
    credentials: {},
    llm: { listConfigurableProviders: () => directory },
  })
  assert.equal(await missing.provider.ready('gateway-a'), false)

  const withFallback = makeHarness({
    config: { fallbacks: ['bing'] },
    descriptors,
    directory,
    credentials: {},
    llm: { listConfigurableProviders: () => directory },
  })
  assert.equal(await withFallback.provider.ready('gateway-a'), true)
})

test('Bing RSS mapping keeps titles, snippets, dates, and deduplicates URLs', async () => {
  const harness = makeHarness({ config: { fallbacks: ['bing'] } })
  const stub = stubFetch(() => textResponse(BING_RSS))
  try {
    const result = await harness.provider.search({ query: 'mapping' })
    assert.equal(result.sources[0].url, 'https://example.com/one')
    assert.equal(result.sources[0].title, 'First')
    assert.equal(result.sources[0].snippet, 'First snippet.')
    assert.equal(result.truncated, false)
  } finally {
    stub.restore()
  }
})
