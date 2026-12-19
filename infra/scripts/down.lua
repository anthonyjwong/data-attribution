#!/usr/bin/env lua

local PROJECT = "rosy-sky-509803-s8"
local ZONE = "us-central1-a"
local CLUSTER = "capstone"
local WHERE = " --cluster " .. CLUSTER .. " --zone " .. ZONE .. " --project " .. PROJECT

io.stdout:setvbuf("no")
os.execute("mkdir -p out/logs")
local LOG = "out/logs/down-" .. os.date("!%Y%m%dT%H%M%SZ") .. ".log"
local log_file = assert(io.open(LOG, "a"))

local function log(line)
  line = os.date("!%H:%M:%SZ ") .. line
  print(line)
  log_file:write(line, "\n")
  log_file:flush()
end

local function quote(text)
  return "'" .. text:gsub("'", "'\\''") .. "'"
end

-- run a command, copying its output
local function try(command)
  log("+ " .. command)
  local ok, how, code = os.execute(
    "bash -c " .. quote("set -o pipefail; " .. command .. " 2>&1 | tee -a " .. LOG)
  )
  log("= " .. how .. " " .. code)
  return ok
end

local function run(command)
  if not try(command) then
    error("failed: " .. command, 0)
  end
end

-- run a command and return its output
local function capture(command)
  log("? " .. command)
  local handle = assert(io.popen(command .. " 2>>" .. LOG))
  local out = handle:read("a")
  local ok, how, code = handle:close()
  for line in out:gmatch("[^\n]+") do
    log("  " .. line)
  end
  log("= " .. how .. " " .. code)
  if not ok then
    error("failed: " .. command, 0)
  end
  return out
end

-- [y/N]
local function confirm(question)
  while true do
    io.write(question .. " [y/N] ")
    local answer = io.read("l")
    if answer == nil then
      log("no answer (end of input): treated as no")
      return false
    end
    answer = answer:lower():match("^%s*(.-)%s*$")
    log("answer: '" .. answer .. "'")
    if answer == "" or answer == "n" or answer == "no" then
      return false
    elseif answer == "y" or answer == "yes" then
      return true
    end
  end
end

local function main()
  log("project " .. PROJECT .. ", zone " .. ZONE .. ", cluster " .. CLUSTER .. ", log " .. LOG)
  run("gcloud container clusters get-credentials " .. CLUSTER .. " --zone " .. ZONE .. " --project " .. PROJECT)

  local active = capture("kubectl get jobs -l app=train"
    .. " -o jsonpath='{range .items[?(@.status.active)]}{.metadata.name}{\"\\n\"}{end}'")
  if active ~= "" then
    if not confirm("Training Jobs above are still running. Stop them and turn the nodes off?") then
      log("Nothing changed.")
      os.exit(1)
    end

    for job in active:gmatch("%S+") do
      run("kubectl patch job " .. job .. " -p '{\"spec\":{\"suspend\":true}}'")
    end
  end

  if capture("kubectl get deployment mlflow --ignore-not-found -o name") ~= "" then
    run("kubectl scale deployment/mlflow --replicas=0")
    try("kubectl wait --for=delete pod -l app=mlflow --timeout=5m")
  else
    log("no MLflow server deployed")
  end

  local failed = 0
  for pool in capture("gcloud container node-pools list" .. WHERE .. " --format='value(name)'"):gmatch("%S+") do
    if not try("gcloud container clusters resize " .. CLUSTER .. " --node-pool " .. pool
        .. " --num-nodes 0 --zone " .. ZONE .. " --project " .. PROJECT .. " --quiet") then
      failed = failed + 1
    end
  end

  try("kubectl get nodes")
  try("kubectl get pvc,pv")
  if failed > 0 then
    error(failed .. " node pool(s) not turned off", 0)
  end
end

local ok, message = pcall(main)
if not ok then
  log("down.lua failed: " .. tostring(message))
  os.exit(1)
end
log("down: nodes off; previous training runs are still saved")
