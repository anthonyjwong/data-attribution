#!/usr/bin/env lua

local PROJECT = "rosy-sky-509803-s8"
local ZONE = "us-central1-a"
local CLUSTER = "capstone"
local WHERE = " --cluster " .. CLUSTER .. " --zone " .. ZONE .. " --project " .. PROJECT

io.stdout:setvbuf("no")
os.execute("mkdir -p out/logs")
local LOG = "out/logs/up-" .. os.date("!%Y%m%dT%H%M%SZ") .. ".log"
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
local function run(command)
  log("+ " .. command)
  local ok, how, code = os.execute(
    "bash -c " .. quote("set -o pipefail; " .. command .. " 2>&1 | tee -a " .. LOG)
  )
  log("= " .. how .. " " .. code)
  if not ok then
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

local function main()
  log("project " .. PROJECT .. ", zone " .. ZONE .. ", cluster " .. CLUSTER .. ", log " .. LOG)
  run("gcloud container clusters get-credentials " .. CLUSTER .. " --zone " .. ZONE .. " --project " .. PROJECT)

  local pools = capture("gcloud container node-pools list" .. WHERE .. " --format='value(name)'")

  if not pools:find("server-pool", 1, true) then
    run("gcloud container node-pools create server-pool" .. WHERE
      .. " --machine-type e2-standard-2 --num-nodes 1")
  elseif capture("kubectl get nodes -l cloud.google.com/gke-nodepool=server-pool -o name") == "" then
    run("gcloud container clusters resize " .. CLUSTER .. " --node-pool server-pool --num-nodes 1"
      .. " --zone " .. ZONE .. " --project " .. PROJECT .. " --quiet")
  else
    log("server-pool already has a node")
  end

  if not pools:find("train-pool", 1, true) then
    run("gcloud container node-pools create train-pool" .. WHERE
      .. " --machine-type n2-standard-8 --num-nodes 0"
      .. " --enable-autoscaling --min-nodes 0 --max-nodes 3"
      .. " --node-taints dedicated=train:NoSchedule")
  else
    log("train-pool exists (autoscales from 0)")
  end

  run("kubectl get nodes -o wide")
end

local ok, message = pcall(main)
if not ok then
  log("up.lua failed: " .. tostring(message))
  os.exit(1)
end
log("up: done")
